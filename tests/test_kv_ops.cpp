// KV kernels vs their reference implementations, plus determinism across thread
// counts and a negative test that a corrupted buffer is actually detected.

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
