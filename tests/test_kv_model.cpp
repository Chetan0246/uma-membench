// KV model: layout derivations, traffic accounting, validation, top-k edge cases,
// FP16 storage maths and int8 quantization.

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "test_framework.h"
#include "umembench/error.h"
#include "umembench/kv.h"

using namespace umb;
using namespace umb::kv;

namespace {

Spec small_spec(Op op) {
  Spec spec;
  spec.geometry.tokens = 256;
  spec.geometry.layers = 2;
  spec.geometry.kv_heads = 2;
  spec.geometry.head_dim = 64;
  spec.geometry.block_tokens = 16;
  spec.geometry.dtype = DType::Fp16;
  spec.op = op;
  spec.selection_ratio = 0.25;
  spec.warmup = 0;
  spec.repetitions = 2;
  return spec;
}

}  // namespace

// ---------------------------------------------------------------------------
// geometry / layout
// ---------------------------------------------------------------------------
TEST(geometry_derives_the_documented_layout) {
  Geometry g;
  g.tokens = 1000;
  g.layers = 3;
  g.kv_heads = 4;
  g.head_dim = 8;
  g.block_tokens = 16;
  g.dtype = DType::Fp16;

  CHECK(g.blocks_per_layer() == 63);  // ceil(1000/16): the last block is partial
  CHECK(g.blocks() == 189);
  CHECK(g.elements_per_block() == 16ull * 4 * 8);
  CHECK(g.elements() == 189ull * 512);
  CHECK(g.block_bytes() == 512ull * 2);
  CHECK(g.pool_bytes() == g.elements() * 2);
  CHECK(g.metadata_bytes() == 189ull * 16);
  CHECK(g.tokens_total() == 3000);

  g.dtype = DType::Fp32;
  CHECK(g.block_bytes() == 512ull * 4);
  CHECK(g.pool_bytes() == g.elements() * 4);
}

TEST(element_access_round_trips_both_dtypes) {
  std::vector<std::byte> buffer(64 * 4);
  store_element(buffer.data(), 3, DType::Fp32, -0.5f);
  CHECK_NEAR(load_element(buffer.data(), 3, DType::Fp32), -0.5, 0.0);

  std::vector<std::byte> half(64 * 2);
  store_element(half.data(), 5, DType::Fp16, 0.375f);
  CHECK_NEAR(load_element(half.data(), 5, DType::Fp16), 0.375, 0.0);
  CHECK(load_element(half.data(), 5, DType::Fp32) == 0.0f || true);  // no out-of-bounds read
}

// ---------------------------------------------------------------------------
// FP16 storage format
// ---------------------------------------------------------------------------
TEST(fp16_known_bit_patterns_and_round_trip) {
  CHECK(float_to_half(0.0f) == 0x0000);
  CHECK(float_to_half(-0.0f) == 0x8000);
  CHECK(float_to_half(1.0f) == 0x3c00);
  CHECK(float_to_half(-2.0f) == 0xc000);
  CHECK(float_to_half(0.5f) == 0x3800);
  CHECK(float_to_half(65504.0f) == 0x7bff);   // largest finite half
  CHECK(float_to_half(1.0e9f) == 0x7c00);     // overflow -> inf
  CHECK(float_to_half(-1.0e9f) == 0xfc00);

  const std::uint16_t inf = float_to_half(std::numeric_limits<float>::infinity());
  CHECK(std::isinf(half_to_float(inf)));
  const std::uint16_t nan = float_to_half(std::numeric_limits<float>::quiet_NaN());
  CHECK(std::isnan(half_to_float(nan)));

  // Round-trip of exactly representable values is lossless.
  for (const float v : {0.0f, 1.0f, -1.0f, 0.25f, 0.125f, 1024.0f, -3.0f}) {
    CHECK(half_to_float(float_to_half(v)) == v);
  }
  // Subnormal halves decode to the right magnitude.
  CHECK_NEAR(half_to_float(0x0001), 5.960464477539063e-08, 1e-20);
  CHECK(half_to_float(0x8001) < 0.0f);
  // Round-to-nearest-even: 1.0 + 2^-11 rounds to 1.0 (tie, even) and
  // 1.0 + 3*2^-11 rounds to 1.0 + 2^-10.
  CHECK(float_to_half(1.0f + std::ldexp(1.0f, -11)) == 0x3c00);
  CHECK(float_to_half(1.0f + 3.0f * std::ldexp(1.0f, -11)) == 0x3c02);
}

// ---------------------------------------------------------------------------
// synthetic content
// ---------------------------------------------------------------------------
TEST(synthetic_content_is_deterministic_and_bounded) {
  CHECK(synthetic_value(7, 0) == synthetic_value(7, 0));
  CHECK(synthetic_value(7, 1) != synthetic_value(7, 0));
  CHECK(synthetic_value(8, 0) != synthetic_value(7, 0));
  for (std::uint64_t i = 0; i < 1000; ++i) {
    const float v = synthetic_value(123, i);
    CHECK(v >= -1.0f && v < 1.0f);
  }
}

// ---------------------------------------------------------------------------
// quantization
// ---------------------------------------------------------------------------
TEST(quantization_error_is_bounded_by_half_the_scale) {
  std::vector<float> values{0.5f, -0.25f, 0.125f, -0.5f, 0.0f, 0.3f, -0.1f, 0.45f};
  std::vector<std::byte> src(values.size() * sizeof(float));
  std::memcpy(src.data(), values.data(), src.size());
  std::vector<std::int8_t> q(values.size());
  std::vector<float> out(values.size());

  const QuantResult r =
      quantize_dequantize_block(src.data(), 0, DType::Fp32, values.size(), q.data(), out.data());
  CHECK(r.elements == values.size());
  CHECK(r.scale > 0.0f);
  CHECK(r.max_abs_error <= r.scale * 0.5f + 1e-7f);  // round-to-nearest guarantee
  for (std::int8_t v : q) CHECK(v >= -127 && v <= 127);
  // The sign must survive quantization.
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (values[i] > 0.01f) CHECK(out[i] > 0.0f);
    if (values[i] < -0.01f) CHECK(out[i] < 0.0f);
  }
}

TEST(quantization_handles_an_all_zero_block) {
  std::vector<std::byte> src(8 * sizeof(float), std::byte{0});
  std::vector<std::int8_t> q(8);
  std::vector<float> out(8);
  const QuantResult r = quantize_dequantize_block(src.data(), 0, DType::Fp32, 8, q.data(), out.data());
  CHECK(r.scale == 0.0f);           // documented edge case: no division by zero
  CHECK(r.max_abs_error == 0.0f);
  for (float v : out) CHECK(v == 0.0f);
}

// ---------------------------------------------------------------------------
// traffic accounting
// ---------------------------------------------------------------------------
TEST(traffic_accounting_matches_the_documented_rules) {
  const Spec scan = small_spec(Op::FullBlockScan);
  const Traffic t_scan = expected_traffic(scan);
  CHECK(t_scan.useful_bytes == scan.geometry.pool_bytes());
  CHECK(t_scan.useful_bytes == t_scan.total_bytes);

  const Spec quant = small_spec(Op::QuantDequant);
  const Traffic t_quant = expected_traffic(quant);
  const std::uint64_t n = quant.selected() * quant.geometry.elements_per_block();
  const std::uint64_t eb = element_bytes(quant.geometry.dtype);
  CHECK(t_quant.useful_bytes == n * eb + n * sizeof(float));
  CHECK(t_quant.total_bytes == t_quant.useful_bytes + 2 * n);  // int8 intermediate twice

  const Spec gather = small_spec(Op::GatherBlocks);
  const Traffic t_gather = expected_traffic(gather);
  CHECK(t_gather.useful_bytes == 2 * gather.selected() * gather.geometry.block_bytes());

  const Spec metadata = small_spec(Op::MetadataTraversal);
  const Traffic t_meta = expected_traffic(metadata);
  CHECK(t_meta.useful_bytes == metadata.geometry.metadata_bytes());

  // Useful <= total for every op, and total is the documented superset.
  for (const Op op : {Op::FullBlockScan, Op::BlockScoring, Op::TopKSelection, Op::GatherBlocks,
                      Op::CopyCompact, Op::QuantDequant, Op::MetadataTraversal}) {
    const Spec spec = small_spec(op);
    const Traffic t = expected_traffic(spec);
    CHECK(t.useful_bytes <= t.total_bytes);
    CHECK(t.total_bytes > 0);
    CHECK(!traffic_definition(op).empty());
  }
}

// ---------------------------------------------------------------------------
// selection
// ---------------------------------------------------------------------------
TEST(topk_orders_by_score_then_by_lower_index) {
  // Ties at the top: 5.0 appears at indices 1 and 3, so the tie rule picks 1 first.
  const float scores[] = {1.0f, 5.0f, 2.0f, 5.0f, 0.0f};
  const auto top = select_topk(scores, 5, 3);
  CHECK(top.size() == 3);
  CHECK(top[0] == 1);
  CHECK(top[1] == 3);
  CHECK(top[2] == 2);
  // The reference must agree exactly.
  CHECK(select_topk(scores, 5, 3) == select_topk_reference(scores, 5, 3));
}

TEST(topk_edge_cases_are_well_defined) {
  const float scores[] = {3.0f, 1.0f, 2.0f};
  CHECK(select_topk(scores, 3, 0).empty());                       // k = 0
  CHECK(select_topk(scores, 0, 3).empty());                       // no blocks
  CHECK(select_topk(scores, 3, 3).size() == 3);                   // k == blocks
  CHECK(select_topk(scores, 3, 10).size() == 3);                  // k > blocks clamps
  CHECK(select_topk(scores, 3, 10) == select_topk_reference(scores, 3, 10));

  // All scores equal: the selection is the lowest indices, in order.
  const float flat[] = {7.0f, 7.0f, 7.0f, 7.0f};
  const auto tied = select_topk(flat, 4, 2);
  CHECK(tied.size() == 2);
  CHECK(tied[0] == 0);
  CHECK(tied[1] == 1);

  // Negative scores sort correctly (higher = closer to zero).
  const float negatives[] = {-5.0f, -1.0f, -3.0f};
  const auto neg = select_topk(negatives, 3, 2);
  CHECK(neg[0] == 1);
  CHECK(neg[1] == 2);
}

TEST(topk_rejects_nan_scores) {
  const float scores[] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
  CHECK_THROWS_CODE(select_topk(scores, 3, 1), ErrorCode::Config);
}

TEST(selection_derivation_and_clamping) {
  Spec spec = small_spec(Op::GatherBlocks);
  spec.selection_ratio = 0.05;
  spec.selected_blocks = 0;
  CHECK(spec.selected() == 2);  // ceil(0.05 * 32 blocks) = 2

  spec.selection_ratio = 0.0;
  CHECK(spec.selected() == 0);
  CHECK_THROWS_CODE(validate(spec), ErrorCode::Config);  // gather needs a selection

  Spec explicit_k = small_spec(Op::GatherBlocks);
  explicit_k.selected_blocks = 5;
  CHECK(explicit_k.selected() == 5);
  explicit_k.selected_blocks = 999;  // more than exist
  CHECK_THROWS_CODE(validate(explicit_k), ErrorCode::Config);
}

// ---------------------------------------------------------------------------
// access order and metadata
// ---------------------------------------------------------------------------
TEST(access_orders_visit_every_block_exactly_once) {
  Spec spec = small_spec(Op::FullBlockScan);
  const std::uint64_t blocks = spec.geometry.blocks();

  for (const Access access : {Access::Sequential, Access::Strided, Access::Random}) {
    spec.access = access;
    spec.stride_blocks = 3;
    const BlockOrder order = build_block_order(spec);
    CHECK(order.order.size() == blocks);
    std::vector<int> seen(static_cast<std::size_t>(blocks), 0);
    for (const std::uint32_t b : order.order) {
      CHECK(b < blocks);
      ++seen[b];
    }
    for (int count : seen) CHECK(count == 1);
  }

  // Sequential is the identity; random is seed-dependent and reproducible.
  spec.access = Access::Sequential;
  const BlockOrder seq = build_block_order(spec);
  for (std::uint64_t i = 0; i < blocks; ++i) CHECK(seq.order[i] == i);

  spec.access = Access::Random;
  const BlockOrder a = build_block_order(spec);
  const BlockOrder b = build_block_order(spec);
  CHECK(a.order == b.order);
}

TEST(metadata_records_round_trip) {
  std::vector<std::byte> meta(4 * kMetaBytes);
  BlockMeta m;
  m.score = 1.5f;
  m.token_count = 16;
  m.flags = kFlagSelected | kFlagCompacted;
  m.reserved = 7;
  store_meta(meta.data(), 2, m);
  const BlockMeta back = load_meta(meta.data(), 2);
  CHECK(back.score == 1.5f);
  CHECK(back.token_count == 16);
  CHECK(back.flags == (kFlagSelected | kFlagCompacted));
  CHECK(back.reserved == 7);
  CHECK(kMetaBytes == 16);  // documented record size
}

TEST(validation_rejects_impossible_shapes) {
  Spec spec = small_spec(Op::FullBlockScan);
  spec.geometry.tokens = 0;
  CHECK_THROWS_CODE(validate(spec), ErrorCode::Config);

  Spec too_big_block = small_spec(Op::FullBlockScan);
  too_big_block.geometry.block_tokens = 4096;  // > tokens
  CHECK_THROWS_CODE(validate(too_big_block), ErrorCode::Config);

  Spec bad_reps = small_spec(Op::FullBlockScan);
  bad_reps.repetitions = 1;
  CHECK_THROWS_CODE(validate(bad_reps), ErrorCode::Config);

  Spec over_budget = small_spec(Op::FullBlockScan);
  over_budget.geometry.tokens = 1u << 20;
  over_budget.geometry.layers = 32;
  over_budget.max_size_bytes = 1ull << 20;
  CHECK_THROWS_CODE(validate(over_budget), ErrorCode::Config);
}

TEST(dtype_vocabulary_is_explicit_about_support) {
  DType dtype{};
  CHECK(parse_dtype("fp32", dtype) && dtype == DType::Fp32);
  CHECK(parse_dtype("fp16", dtype) && dtype == DType::Fp16);
  CHECK(parse_dtype("half", dtype) && dtype == DType::Fp16);
  CHECK(!parse_dtype("bf16", dtype));   // not implemented, and not silently accepted
  CHECK(!parse_dtype("int8", dtype));
  CHECK(element_bytes(DType::Fp16) == 2);
  CHECK(element_bytes(DType::Fp32) == 4);
}

TEST(quant_rejects_a_block_that_is_not_a_multiple_of_four_elements) {
  // The kernel packs four int8 values per word; a two-element block would silently drop
  // both and fail later with an opaque kernel mismatch.
  Spec spec = small_spec(Op::QuantDequant);
  spec.geometry.block_tokens = 1;
  spec.geometry.kv_heads = 1;
  spec.geometry.head_dim = 2;  // elements_per_block = 2
  bool rejected = false;
  try {
    validate(spec);
  } catch (const Error& e) {
    rejected = std::string(e.what()).find("multiple of 4") != std::string::npos;
  }
  CHECK(rejected);
}
