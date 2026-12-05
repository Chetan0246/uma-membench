// KV kernels vs their reference implementations, plus determinism across thread
// counts and a negative test that a corrupted buffer is actually detected.

#include <cmath>
#include <cstring>
#include <vector>

#include "test_framework.h"
#include "umembench/error.h"
#include "umembench/kv.h"

using namespace umb;
using namespace umb::kv;

namespace {

/// Allocates everything a spec needs (mirrors the driver, no timing).
struct Harness {
  std::vector<std::vector<std::byte>> blocks;
  Workspace ws;

  std::byte* alloc(std::uint64_t bytes) {
    if (bytes == 0) return nullptr;
    blocks.emplace_back(static_cast<std::size_t>(bytes));
    return blocks.back().data();
  }

  explicit Harness(const Spec& spec) {
    const Geometry& g = spec.geometry;
    ws.pool = alloc(g.pool_bytes());
    ws.pool_bytes = g.pool_bytes();
    ws.metadata = alloc(g.metadata_bytes());
    ws.scores = alloc(g.score_bytes());
    ws.ref_scores = alloc(g.score_bytes());
    if (spec.op == Op::GatherBlocks || spec.op == Op::CopyCompact) {
      ws.dst = alloc(spec.selected() * g.block_bytes());
      ws.ref_dst = alloc(spec.selected() * g.block_bytes());
      if (spec.op == Op::CopyCompact) {
        ws.dst_meta = alloc(spec.selected() * kMetaBytes);
        ws.ref_dst_meta = alloc(spec.selected() * kMetaBytes);
      }
    }
    if (spec.op == Op::QuantDequant) {
      const std::uint64_t n = spec.selected() * g.elements_per_block();
      ws.quant_i8 = reinterpret_cast<std::int8_t*>(alloc(n));
      ws.quant_out = reinterpret_cast<float*>(alloc(n * sizeof(float)));
      ws.ref_quant_i8 = reinterpret_cast<std::int8_t*>(alloc(n));
      ws.ref_quant_out = reinterpret_cast<float*>(alloc(n * sizeof(float)));
    }
    prepare(spec);
  }

  /// Deterministic content + metadata + (optionally) scores and selection.
  void prepare(const Spec& spec) {
    const Geometry& g = spec.geometry;
    fill_pool(ws.pool, g.elements(), g.dtype, spec.seed);
    for (std::uint64_t b = 0; b < g.blocks(); ++b) {
      BlockMeta meta;
      meta.token_count = static_cast<std::uint16_t>(g.block_tokens);
      meta.reserved = static_cast<std::uint32_t>(b);
      store_meta(ws.metadata, b, meta);
    }
    ws.order = build_block_order(spec).order;
    if (spec.op != Op::FullBlockScan && spec.op != Op::MetadataTraversal) {
      Spec scoring;
      scoring.op = Op::BlockScoring;
      scoring.geometry = g;
      scoring.access = Access::Sequential;
      scoring.threads = 1;
      scoring.repetitions = 2;
      scoring.seed = spec.seed;
      run_op(scoring, ws, 1);
      if (spec.op != Op::BlockScoring) {
        ws.selected = select_topk(reinterpret_cast<const float*>(ws.scores), g.blocks(),
                                  spec.selected());
        for (const std::uint32_t block : ws.selected) {
          BlockMeta meta = load_meta(ws.metadata, block);
          meta.score = reinterpret_cast<const float*>(ws.scores)[block];
          meta.flags = static_cast<std::uint16_t>(meta.flags | kFlagSelected);
          store_meta(ws.metadata, block, meta);
        }
      }
    }
  }
};

Spec make_spec(Op op, DType dtype = DType::Fp16) {
  Spec spec;
  spec.op = op;
  spec.geometry.tokens = 256;
  spec.geometry.layers = 2;
  spec.geometry.kv_heads = 2;
  spec.geometry.head_dim = 64;
  spec.geometry.block_tokens = 16;
  spec.geometry.dtype = dtype;
  spec.selection_ratio = 0.25;
  spec.warmup = 0;
  spec.repetitions = 2;
  spec.seed = 4242;
  return spec;
}

const Op kAllOps[] = {Op::FullBlockScan, Op::BlockScoring,   Op::TopKSelection, Op::GatherBlocks,
                      Op::CopyCompact,   Op::QuantDequant,   Op::MetadataTraversal};

}  // namespace

TEST(every_op_matches_its_reference_in_both_dtypes) {
  for (const DType dtype : {DType::Fp32, DType::Fp16}) {
    for (const Op op : kAllOps) {
      const Spec spec = make_spec(op, dtype);
      Harness h(spec);
      const OpOutcome got = run_op(spec, h.ws, 1);
      const OpOutcome expected = run_op_reference(spec, h.ws);
      const std::string mismatch = compare_outcomes(spec, got, expected, h.ws);
      if (!mismatch.empty()) {
        std::printf("  op=%s dtype=%s: %s\n", std::string(to_string(op)).c_str(),
                    std::string(to_string(dtype)).c_str(), mismatch.c_str());
      }
      CHECK(mismatch.empty());
      CHECK(got.elements_visited > 0 || op == Op::TopKSelection);
    }
  }
}

TEST(results_do_not_depend_on_the_thread_count) {
  for (const Op op : kAllOps) {
    const Spec spec = make_spec(op);
    Harness serial(spec);
    const OpOutcome one = run_op(spec, serial.ws, 1);

    // Re-run the same op with 4 workers on a fresh harness: checksums and counts must
    // be identical (that is what makes the reference comparison meaningful).
    Harness parallel(spec);
    const OpOutcome many = run_op(spec, parallel.ws, 4);
    CHECK(many.checksum == one.checksum);
    CHECK(many.blocks_visited == one.blocks_visited);
    CHECK(many.elements_visited == one.elements_visited);
    CHECK(many.ties_resolved == one.ties_resolved);
    CHECK(parallel.ws.selected == serial.ws.selected);
  }
}

TEST(corrupted_gather_buffer_is_detected) {
  Spec spec = make_spec(Op::GatherBlocks);
  Harness h(spec);
  (void)run_op(spec, h.ws, 1);
  const OpOutcome reference = run_op_reference(spec, h.ws);
  const OpOutcome measured = run_op(spec, h.ws, 1);
  CHECK(compare_outcomes(spec, measured, reference, h.ws).empty());

  // Flip one byte in the gathered output: the comparison must notice.
  h.ws.dst[17] ^= std::byte{0x01};
  const std::string mismatch = compare_outcomes(spec, measured, reference, h.ws);
  CHECK(!mismatch.empty());
  CHECK(mismatch.find("gathered") != std::string::npos);
}

TEST(corrupted_metadata_compaction_is_detected) {
  Spec spec = make_spec(Op::CopyCompact);
  Harness h(spec);
  (void)run_op(spec, h.ws, 1);
  const OpOutcome reference = run_op_reference(spec, h.ws);
  const OpOutcome measured = run_op(spec, h.ws, 1);
  CHECK(compare_outcomes(spec, measured, reference, h.ws).empty());
  h.ws.dst_meta[3] ^= std::byte{0x10};
  CHECK(!compare_outcomes(spec, measured, reference, h.ws).empty());
}

TEST(wrong_selection_is_detected) {
  Spec spec = make_spec(Op::TopKSelection);
  Harness h(spec);
  (void)run_op(spec, h.ws, 1);
  const OpOutcome reference = run_op_reference(spec, h.ws);
  const OpOutcome measured = run_op(spec, h.ws, 1);
  CHECK(compare_outcomes(spec, measured, reference, h.ws).empty());

  // Swap two selected ids: the reference comparison must fail.
  if (h.ws.selected.size() >= 2) {
    std::swap(h.ws.selected[0], h.ws.selected[1]);
    CHECK(!compare_outcomes(spec, measured, reference, h.ws).empty());
  }
}

TEST(quantization_reports_bounded_error) {
  // One selected block, so the reported mean scale IS the scale that bounds the
  // error (with several blocks the guarantee is per block, not against the mean).
  Spec spec = make_spec(Op::QuantDequant);
  spec.selected_blocks = 1;
  Harness h(spec);
  const OpOutcome outcome = run_op(spec, h.ws, 2);
  const std::uint64_t n = spec.selected() * spec.geometry.elements_per_block();
  CHECK(outcome.quant.elements == n);
  CHECK(outcome.quant.scale > 0.0f);
  CHECK(outcome.quant.max_abs_error <= outcome.quant.scale * 0.5f + 1e-6f);
  CHECK(outcome.quant.mean_abs_error <= static_cast<double>(outcome.quant.max_abs_error) + 1e-9);
}

TEST(f16c_and_scalar_decode_are_bit_identical) {
  if (!fp16_f16c_available()) {
    std::printf("  skipped: build has no F16C/AVX2\n");
    return;
  }
  // Every finite binary16 pattern: normals, subnormals, zeros, negatives. NaN payloads
  // are excluded because NaN != NaN would make the comparison meaningless (and the
  // decoders are allowed to differ in payload propagation).
  std::vector<std::uint16_t> halves;
  halves.reserve(65536);
  for (std::uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
    const auto value = static_cast<std::uint16_t>(bits);
    const bool is_nan = ((bits >> 10) & 0x1Fu) == 0x1Fu && (bits & 0x3FFu) != 0;
    if (!is_nan) halves.push_back(value);
  }
  std::vector<float> scalar(halves.size());
  std::vector<float> vectorised(halves.size());
  half_to_float_batch(halves.data(), scalar.data(), halves.size(), Fp16Conv::Scalar);
  half_to_float_batch(halves.data(), vectorised.data(), halves.size(), Fp16Conv::F16c);
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < halves.size(); ++i) {
    // Bitwise comparison, including the sign of zero.
    if (std::memcmp(&scalar[i], &vectorised[i], sizeof(float)) != 0) ++mismatches;
  }
  CHECK(mismatches == 0);
  CHECK(halves.size() == 65536 - 2046);  // 2^15 sign x 2^10 mantissa NaN patterns
}

TEST(every_op_verifies_in_both_decode_modes) {
  for (const Fp16Conv conv : {Fp16Conv::Scalar, Fp16Conv::F16c}) {
    for (const Op op : kAllOps) {
      Spec spec = make_spec(op, DType::Fp16);
      spec.fp16_conv = conv;
      Harness h(spec);
      const OpOutcome got = run_op(spec, h.ws, 2);
      const OpOutcome expected = run_op_reference(spec, h.ws);
      const std::string mismatch = compare_outcomes(spec, got, expected, h.ws);
      if (!mismatch.empty()) {
        std::printf("  op=%s conv=%s: %s\n", std::string(to_string(op)).c_str(),
                    std::string(to_string(conv)).c_str(), mismatch.c_str());
      }
      CHECK(mismatch.empty());
    }
  }
}

TEST(scoring_agrees_between_decode_modes_within_rounding) {
  if (!fp16_f16c_available()) return;
  // The F16C path uses fused multiply-add, so scores differ from the scalar path in the
  // last ULPs - documented, and bounded here. The *decoded values* are bit-identical
  // (previous test), so this tolerance only covers accumulation.
  Spec scalar = make_spec(Op::BlockScoring, DType::Fp16);
  scalar.fp16_conv = Fp16Conv::Scalar;
  Harness a(scalar);
  run_op(scalar, a.ws, 1);

  Spec f16c = scalar;
  f16c.fp16_conv = Fp16Conv::F16c;
  Harness b(f16c);
  run_op(f16c, b.ws, 1);

  const std::uint64_t blocks = scalar.geometry.blocks();
  const auto* sa = reinterpret_cast<const float*>(a.ws.scores);
  const auto* sb = reinterpret_cast<const float*>(b.ws.scores);
  double worst = 0.0;
  for (std::uint64_t i = 0; i < blocks; ++i) {
    const double rel = std::fabs(static_cast<double>(sa[i]) - static_cast<double>(sb[i])) /
                       std::max(1e-9, std::fabs(static_cast<double>(sa[i])));
    worst = std::max(worst, rel);
  }
  std::printf("  worst relative score difference: %.3g\n", worst);
  CHECK(worst < 1e-5);
}

TEST(scan_and_metadata_folds_are_position_sensitive) {
  // Two identical geometries with different seeds must produce different folds,
  // otherwise the checksum would not detect a mix-up between pools.
  const Spec spec = make_spec(Op::FullBlockScan);
  Harness a(spec);
  Spec other = spec;
  other.seed = spec.seed + 1;
  Harness b(other);
  const OpOutcome fa = run_op(spec, a.ws, 1);
  const OpOutcome fb = run_op(other, b.ws, 1);
  CHECK(fa.checksum != fb.checksum);
}

// ---------------------------------------------------------------------------
// The GPU verifier is the only thing between a shader bug and a published GPU number.
// These tests need no device: they populate the workspace the way the GPU would and check
// that the verifier accepts a match and rejects corruption for each tolerance class.
// ---------------------------------------------------------------------------
namespace {

/// Copies the CPU reference outputs into the "measured" slots, as a correct GPU pass would.
void copy_reference_to_measured(const Spec& spec, Workspace& ws) {
  const Geometry& g = spec.geometry;
  const std::size_t k = ws.selected.size();
  switch (spec.op) {
    case Op::GatherBlocks:
    case Op::CopyCompact:
      std::memcpy(ws.dst, ws.ref_dst, k * g.block_bytes());
      if (spec.op == Op::CopyCompact) {
        std::memcpy(ws.dst_meta, ws.ref_dst_meta, k * kMetaBytes);
      }
      break;
    case Op::QuantDequant: {
      const std::size_t n = k * g.elements_per_block();
      std::memcpy(ws.quant_i8, ws.ref_quant_i8, n * sizeof(std::int8_t));
      std::memcpy(ws.quant_out, ws.ref_quant_out, n * sizeof(float));
      break;
    }
    case Op::BlockScoring:
      std::memcpy(ws.scores, ws.ref_scores, static_cast<std::size_t>(g.score_bytes()));
      break;
    default:
      break;
  }
}

}  // namespace

TEST(gpu_verifier_accepts_a_matching_pass_for_every_op_class) {
  if (!kv_gpu_supports(Op::FullBlockScan)) {
    std::printf("  skipped: this build has no Vulkan support\n");
    return;
  }
  for (const Op op : {Op::FullBlockScan, Op::BlockScoring, Op::GatherBlocks, Op::CopyCompact,
                      Op::QuantDequant}) {
    Spec spec = make_spec(op);
    Harness h(spec);
    const OpOutcome reference = run_op_reference(spec, h.ws);
    copy_reference_to_measured(spec, h.ws);
    const std::string verdict =
        verify_gpu_against_reference(spec, h.ws, reference.checksum, reference);
    if (!verdict.empty()) std::printf("  op=%s: %s\n", std::string(to_string(op)).c_str(), verdict.c_str());
    CHECK(verdict.empty());
  }
}

TEST(gpu_verifier_rejects_corrupted_outputs) {
  if (!kv_gpu_supports(Op::FullBlockScan)) {
    std::printf("  skipped: this build has no Vulkan support\n");
    return;
  }

  // Exact classes: one flipped byte must be caught.
  for (const Op op : {Op::GatherBlocks, Op::CopyCompact}) {
    const Spec spec = make_spec(op);
    Harness h(spec);
    const OpOutcome reference = run_op_reference(spec, h.ws);
    copy_reference_to_measured(spec, h.ws);
    CHECK(verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
    h.ws.dst[7] ^= std::byte{0x01};
    CHECK(!verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
    if (op == Op::CopyCompact) {
      copy_reference_to_measured(spec, h.ws);
      h.ws.dst_meta[3] ^= std::byte{0x10};
      CHECK(!verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
    }
  }

  // Scan: a wrong fold is caught.
  {
    const Spec spec = make_spec(Op::FullBlockScan);
    Harness h(spec);
    const OpOutcome reference = run_op_reference(spec, h.ws);
    CHECK(verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
    CHECK(!verify_gpu_against_reference(spec, h.ws, reference.checksum ^ 1u, reference).empty());
  }

  // Scoring: a doubled score is far outside the tolerance.
  {
    const Spec spec = make_spec(Op::BlockScoring, DType::Fp16);
    Harness h(spec);
    const OpOutcome reference = run_op_reference(spec, h.ws);
    copy_reference_to_measured(spec, h.ws);
    CHECK(verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
    reinterpret_cast<float*>(h.ws.scores)[0] *= 2.0f;
    CHECK(!verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
  }

  // Quant: one LSB is allowed by contract, three is a bug.
  {
    Spec spec = make_spec(Op::QuantDequant, DType::Fp16);
    spec.selected_blocks = 1;
    Harness h(spec);
    const OpOutcome reference = run_op_reference(spec, h.ws);
    copy_reference_to_measured(spec, h.ws);
    CHECK(verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());

    const int ref_value = static_cast<int>(h.ws.ref_quant_i8[0]);
    h.ws.quant_i8[0] = static_cast<std::int8_t>(ref_value >= 0 ? ref_value + 1 : ref_value - 1);
    CHECK(verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());

    h.ws.quant_i8[0] = static_cast<std::int8_t>(ref_value >= 0 ? ref_value + 3 : ref_value - 3);
    CHECK(!verify_gpu_against_reference(spec, h.ws, reference.checksum, reference).empty());
  }
}
