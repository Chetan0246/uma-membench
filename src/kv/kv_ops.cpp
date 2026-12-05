// KV-shaped operation kernels plus their naive reference implementations.
//
// Determinism rule that makes validation possible: every reduction is either
// order-independent (XOR fold) or confined to a single block processed serially in
// element order. Results therefore never depend on the thread count, so a threaded
// run can be compared bit-for-bit against a single-threaded reference.
//
// Validation is structural, not statistical: index arrays are compared element-wise,
// gathered/compacted bytes with memcmp, per-block scores bitwise, and quantization
// with its exact integer intermediate.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <cstdio>
#include <sstream>
#include <thread>
#include <vector>

#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#endif

#include "umembench/kv.h"

namespace umb::kv {
namespace {

struct OutBufs {
  std::byte* dst = nullptr;
  std::byte* dst_meta = nullptr;
  std::int8_t* quant_i8 = nullptr;
  float* quant_out = nullptr;
  std::byte* scores = nullptr;
  std::vector<std::uint32_t>* selected = nullptr;
};

OutBufs pick_outputs(Workspace& ws, bool reference) {
  OutBufs out;
  out.dst = reference ? ws.ref_dst : ws.dst;
  out.dst_meta = reference ? ws.ref_dst_meta : ws.dst_meta;
  out.quant_i8 = reference ? ws.ref_quant_i8 : ws.quant_i8;
  out.quant_out = reference ? ws.ref_quant_out : ws.quant_out;
  out.selected = reference ? &ws.ref_selected : &ws.selected;
  out.scores = reference ? ws.ref_scores : ws.scores;
  return out;
}

/// XOR fold over the bit pattern of every element in [first, first+count).
/// For FP16 the 16-bit pattern is zero-extended; this keeps the fold exact and
/// independent of how the elements were produced.
std::uint64_t fold_elements(const std::byte* region, std::uint64_t first, std::uint64_t count,
                           DType dtype) {
  std::uint64_t acc = 0;
  if (dtype == DType::Fp32) {
    const std::byte* p = region + first * sizeof(std::uint32_t);
    for (std::uint64_t i = 0; i < count; ++i) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, p + i * sizeof(bits), sizeof(bits));
      acc ^= bits;
    }
  } else {
    const std::byte* p = region + first * sizeof(std::uint16_t);
    for (std::uint64_t i = 0; i < count; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, p + i * sizeof(bits), sizeof(bits));
      acc ^= bits;
    }
  }
  return acc;
}

/// Sum of squares for one block, accumulated serially in element order so the score
/// is independent of thread count (each block is owned by exactly one worker).
#if defined(__F16C__) && defined(__AVX2__)
/// Sum of squares for one FP16 block, eight elements per iteration.
///
/// Decoding with `_mm256_cvtph_ps` instead of one scalar `vcvtph2ps` per element, and
/// accumulating with a fused multiply-add, is what closes the gap to the FP32 path
/// (disassembly before the change showed only scalar `vcvtph2ps %xmm` in the binary).
/// The horizontal sum is in a fixed order, so a block's score is reproducible; it
/// differs from the scalar path by a few ULPs because FMA rounds once, which is why the
/// scalar mode is kept and cross-mode agreement is asserted within a tolerance.
float block_score_f16c(const std::byte* base, std::uint64_t count) {
  const auto* halves = reinterpret_cast<const std::uint16_t*>(base);
  __m256 acc = _mm256_setzero_ps();
  std::uint64_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(halves + i));
    const __m256 v = _mm256_cvtph_ps(packed);
    acc = _mm256_fmadd_ps(v, v, acc);
  }
  __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  sum128 = _mm_hadd_ps(sum128, sum128);
  sum128 = _mm_hadd_ps(sum128, sum128);
  float sum = _mm_cvtss_f32(sum128);
  for (; i < count; ++i) {
    const float v = half_to_float(halves[i]);
    sum += v * v;
  }
  return sum;
}
#endif

/// Sum of squares for one block.
///
/// Four independent lanes, summed in a fixed order at the end: with a single
/// accumulator the reduction is a serial add chain (measured: 3.9 GB/s against 23.8
/// GB/s for the scan at the same geometry — the loop measured add latency, not
/// memory). The reference uses this same function and each block is still processed
/// serially by one worker, so results stay deterministic and thread-count
/// independent.
float block_score(const std::byte* pool, std::uint64_t element_offset, std::uint64_t count,
                 DType dtype, Fp16Conv conv) {
#if defined(__F16C__) && defined(__AVX2__)
  if (dtype == DType::Fp16 && resolve_fp16_conv(conv) == Fp16Conv::F16c) {
    return block_score_f16c(pool + element_offset * sizeof(std::uint16_t), count);
  }
#else
  (void)conv;
#endif
  float lane[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  std::uint64_t i = 0;
  if (dtype == DType::Fp32) {
    const auto* p = reinterpret_cast<const float*>(pool + element_offset * sizeof(float));
    for (; i + 4 <= count; i += 4) {
      lane[0] += p[i] * p[i];
      lane[1] += p[i + 1] * p[i + 1];
      lane[2] += p[i + 2] * p[i + 2];
      lane[3] += p[i + 3] * p[i + 3];
    }
    for (; i < count; ++i) lane[0] += p[i] * p[i];
  } else {
    const std::byte* base = pool + element_offset * sizeof(std::uint16_t);
    auto at = [base](std::uint64_t k) {
      std::uint16_t h = 0;
      std::memcpy(&h, base + k * sizeof(std::uint16_t), sizeof(h));
      return half_to_float(h);
    };
    for (; i + 4 <= count; i += 4) {
      lane[0] += at(i) * at(i);
      lane[1] += at(i + 1) * at(i + 1);
      lane[2] += at(i + 2) * at(i + 2);
      lane[3] += at(i + 3) * at(i + 3);
    }
    for (; i < count; ++i) {
      const float v = at(i);
      lane[0] += v * v;
    }
  }
  return (lane[0] + lane[1]) + (lane[2] + lane[3]);
}


}  // namespace

// ---------------------------------------------------------------------------
// slice execution
// ---------------------------------------------------------------------------
SliceResult run_op_slice(const Spec& spec, Workspace& ws, std::uint64_t begin,
                         std::uint64_t end, bool reference) {
  const Geometry& g = spec.geometry;
  const std::uint64_t blocks = g.blocks();
  const std::uint64_t per_block = g.elements_per_block();
  const std::uint64_t block_bytes = g.block_bytes();
  const OutBufs out = pick_outputs(ws, reference);

  SliceResult result;
  const std::uint64_t k = ws.selected.size() > 0 ? ws.selected.size() : spec.selected();

  switch (spec.op) {
    case Op::FullBlockScan: {
      // positions are indices into the access order
      for (std::uint64_t pos = begin; pos < end; ++pos) {
        const std::uint64_t block = ws.order.empty() ? pos : ws.order[pos];
        result.checksum ^= fold_elements(ws.pool, block * per_block, per_block, g.dtype);
        ++result.blocks;
        result.elements += per_block;
      }
      return result;
    }
    case Op::BlockScoring: {
      auto* scores = reinterpret_cast<float*>(out.scores);
      for (std::uint64_t pos = begin; pos < end; ++pos) {
        const std::uint64_t block = ws.order.empty() ? pos : ws.order[pos];
        scores[block] =
            block_score(ws.pool, block * per_block, per_block, g.dtype, spec.fp16_conv);
        ++result.blocks;
        result.elements += per_block;
      }
      return result;
    }
    case Op::TopKSelection: {
      // Serial by construction: a global top-k needs a single ranking. `threads > 1`
      // is recorded, and the driver notes that this operation is serial.
      if (begin != 0) return result;
      const auto* scores = reinterpret_cast<const float*>(ws.scores);
      *out.selected = select_topk(scores, blocks, k);
      result.selected = out.selected->size();
      result.blocks = blocks;
      result.elements = blocks;
      // Count selections whose rank was decided by the index tie rule.
      for (const std::uint32_t id : *out.selected) {
        for (std::uint64_t other = 0; other < blocks; ++other) {
          if (other == id) continue;
          if (scores[other] != scores[id]) continue;
          if (std::find(out.selected->begin(), out.selected->end(), other) != out.selected->end()) {
            continue;  // both selected: not a tie decision
          }
          ++result.ties;
          break;
        }
      }
      return result;
    }
    case Op::GatherBlocks: {
      for (std::uint64_t i = begin; i < end; ++i) {
        const std::uint64_t block = ws.selected[i];
        std::memcpy(out.dst + i * block_bytes, ws.pool + block * block_bytes, block_bytes);
        ++result.blocks;
        result.elements += per_block;
      }
      return result;
    }
    case Op::CopyCompact: {
      for (std::uint64_t i = begin; i < end; ++i) {
        const std::uint64_t block = ws.selected[i];
        std::memcpy(out.dst + i * block_bytes, ws.pool + block * block_bytes, block_bytes);
        BlockMeta meta = load_meta(ws.metadata, block);
        meta.flags = static_cast<std::uint16_t>(meta.flags | kFlagCompacted);
        store_meta(out.dst_meta, i, meta);
        // Checksum keeps the compaction verifiable even if a caller forgets memcmp.
        std::uint64_t a = 0, b = 0;
        std::memcpy(&a, ws.metadata + block * kMetaBytes, 8);
        std::memcpy(&b, ws.metadata + block * kMetaBytes + 8, 8);
        result.checksum ^= a ^ b;
        ++result.blocks;
        result.elements += per_block;
      }
      return result;
    }
    case Op::QuantDequant: {
      for (std::uint64_t i = begin; i < end; ++i) {
        const std::uint64_t block = ws.selected[i];
        const QuantResult q = quantize_dequantize_block(
            ws.pool, block * per_block, g.dtype, per_block, out.quant_i8 + i * per_block,
            out.quant_out + i * per_block, spec.fp16_conv);
        result.quant_error_sum += q.mean_abs_error * static_cast<double>(q.elements);
        result.quant_scale_sum += static_cast<double>(q.scale);
        result.quant_max_error = std::max(result.quant_max_error, q.max_abs_error);
        result.quant_elements += q.elements;
        ++result.quant_blocks;
        ++result.blocks;
        result.elements += per_block;
      }
      return result;
    }
    case Op::MetadataTraversal: {
      for (std::uint64_t pos = begin; pos < end; ++pos) {
        const std::uint64_t block = ws.order.empty() ? pos : ws.order[pos];
        const std::byte* p = ws.metadata + block * kMetaBytes;
        std::uint64_t a = 0, b = 0;
        std::memcpy(&a, p, 8);
        std::memcpy(&b, p + 8, 8);
        result.checksum ^= a ^ b;
        const BlockMeta meta = load_meta(ws.metadata, block);
        if ((meta.flags & kFlagSelected) != 0) ++result.selected;
        ++result.blocks;
        result.elements += 1;
      }
      return result;
    }
  }
  return result;
}

// ---------------------------------------------------------------------------
// whole-op execution
// ---------------------------------------------------------------------------
namespace {

OpOutcome merge_slices(const std::vector<SliceResult>& slices) {
  OpOutcome outcome;
  double error_sum = 0.0;
  double scale_sum = 0.0;
  std::uint64_t quant_elements = 0;
  std::uint64_t quant_blocks = 0;
  for (const auto& slice : slices) {
    outcome.checksum ^= slice.checksum;
    outcome.blocks_visited += slice.blocks;
    outcome.elements_visited += slice.elements;
    outcome.selected += slice.selected;
    outcome.ties_resolved += slice.ties;
    error_sum += slice.quant_error_sum;
    scale_sum += slice.quant_scale_sum;
    outcome.quant.max_abs_error = std::max(outcome.quant.max_abs_error, slice.quant_max_error);
    quant_elements += slice.quant_elements;
    quant_blocks += slice.quant_blocks;
  }
  outcome.quant.elements = quant_elements;
  if (quant_elements > 0) outcome.quant.mean_abs_error = error_sum / static_cast<double>(quant_elements);
  if (quant_blocks > 0) outcome.quant.scale = static_cast<float>(scale_sum / static_cast<double>(quant_blocks));
  return outcome;
}

}  // namespace

OpOutcome run_op(const Spec& spec, Workspace& ws, int threads) {
  const int workers = std::max(1, threads);
  const bool serial = spec.op == Op::TopKSelection;

  std::uint64_t total = 0;
  switch (spec.op) {
    case Op::FullBlockScan:
    case Op::BlockScoring:
    case Op::MetadataTraversal:
      total = spec.geometry.blocks();
      break;
    case Op::TopKSelection:
      total = spec.geometry.blocks();
      break;
    default:
      total = ws.selected.size();
      break;
  }

  std::vector<SliceResult> slices;
  if (serial || workers == 1 || total == 0) {
    slices.push_back(run_op_slice(spec, ws, 0, total, false));
  } else {
    slices.resize(static_cast<std::size_t>(workers));
    const std::uint64_t per = (total + static_cast<std::uint64_t>(workers) - 1) /
                              static_cast<std::uint64_t>(workers);
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(workers));
    for (int w = 0; w < workers; ++w) {
      const std::uint64_t begin = std::min(total, per * static_cast<std::uint64_t>(w));
      const std::uint64_t end = std::min(total, begin + per);
      pool.emplace_back([&spec, &ws, begin, end, w, &slices] {
        slices[static_cast<std::size_t>(w)] = run_op_slice(spec, ws, begin, end, false);
      });
    }
    for (auto& t : pool) t.join();
  }

  OpOutcome outcome = merge_slices(slices);
  // For top-k the slice already reported how many ids it wrote; keep it consistent
  // with the buffer that was actually filled.
  if (spec.op == Op::TopKSelection) outcome.selected = ws.selected.size();
  return outcome;
}

OpOutcome run_op_reference(const Spec& spec, Workspace& ws) {
  const std::uint64_t total = (spec.op == Op::FullBlockScan || spec.op == Op::BlockScoring ||
                               spec.op == Op::TopKSelection || spec.op == Op::MetadataTraversal)
                                  ? spec.geometry.blocks()
                                  : ws.selected.size();
  const SliceResult slice = run_op_slice(spec, ws, 0, total, true);
  OpOutcome outcome;
  outcome.checksum = slice.checksum;
  outcome.blocks_visited = slice.blocks;
  outcome.elements_visited = slice.elements;
  outcome.ties_resolved = slice.ties;
  outcome.quant.max_abs_error = slice.quant_max_error;
  outcome.quant.elements = slice.quant_elements;
  if (slice.quant_elements > 0) {
    outcome.quant.mean_abs_error = slice.quant_error_sum / static_cast<double>(slice.quant_elements);
  }
  if (slice.quant_blocks > 0) {
    outcome.quant.scale =
        static_cast<float>(slice.quant_scale_sum / static_cast<double>(slice.quant_blocks));
  }
  outcome.selected = (spec.op == Op::TopKSelection) ? ws.ref_selected.size() : ws.selected.size();
  return outcome;
}

// ---------------------------------------------------------------------------
// comparison
// ---------------------------------------------------------------------------
std::string compare_outcomes(const Spec& spec, const OpOutcome& got, const OpOutcome& expected,
                             Workspace& ws) {
  const Geometry& g = spec.geometry;
  std::ostringstream mismatch;
  auto fail = [&mismatch](const std::string& what) { mismatch << what << "; "; };

  if (got.checksum != expected.checksum) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "checksum 0x%016llx != reference 0x%016llx",
                  static_cast<unsigned long long>(got.checksum),
                  static_cast<unsigned long long>(expected.checksum));
    fail(buf);
  }
  if (got.blocks_visited != expected.blocks_visited) {
    fail("blocks " + std::to_string(got.blocks_visited) + " != " +
         std::to_string(expected.blocks_visited));
  }
  if (got.elements_visited != expected.elements_visited) {
    fail("elements " + std::to_string(got.elements_visited) + " != " +
         std::to_string(expected.elements_visited));
  }
  if (got.ties_resolved != expected.ties_resolved) {
    fail("ties " + std::to_string(got.ties_resolved) + " != " +
         std::to_string(expected.ties_resolved));
  }

  switch (spec.op) {
    case Op::TopKSelection: {
      if (ws.selected != ws.ref_selected) {
        const auto diverged = static_cast<std::size_t>(std::mismatch(
            ws.selected.begin(), ws.selected.end(), ws.ref_selected.begin()).first -
                                                    ws.selected.begin());
        fail("top-k selection differs at position " + std::to_string(diverged) + " (got " +
             std::to_string(ws.selected.size()) + " ids, reference " +
             std::to_string(ws.ref_selected.size()) + ")");
      }
      break;
    }
    case Op::GatherBlocks:
    case Op::CopyCompact: {
      const std::uint64_t bytes = static_cast<std::uint64_t>(ws.selected.size()) * g.block_bytes();
      if (std::memcmp(ws.dst, ws.ref_dst, static_cast<std::size_t>(bytes)) != 0) {
        fail("gathered/compacted KV bytes differ from the reference");
      }
      if (spec.op == Op::CopyCompact) {
        const std::uint64_t meta_bytes =
            static_cast<std::uint64_t>(ws.selected.size()) * kMetaBytes;
        if (std::memcmp(ws.dst_meta, ws.ref_dst_meta, static_cast<std::size_t>(meta_bytes)) != 0) {
          fail("compacted metadata differs from the reference");
        }
      }
      break;
    }
    case Op::QuantDequant: {
      const std::uint64_t n =
          static_cast<std::uint64_t>(ws.selected.size()) * g.elements_per_block();
      if (std::memcmp(ws.quant_i8, ws.ref_quant_i8, static_cast<std::size_t>(n)) != 0) {
        fail("int8 quantized intermediate differs from the reference");
      }
      if (std::memcmp(ws.quant_out, ws.ref_quant_out,
                      static_cast<std::size_t>(n * sizeof(float))) != 0) {
        fail("dequantized output differs from the reference");
      }
      if (got.quant.max_abs_error != expected.quant.max_abs_error) {
        fail("max quantization error differs from the reference");
      }
      break;
    }
    case Op::BlockScoring: {
      const std::uint64_t bytes = g.blocks() * sizeof(float);
      if (std::memcmp(ws.scores, ws.ref_scores, static_cast<std::size_t>(bytes)) != 0) {
        fail("block scores differ from the reference");
      }
      break;
    }
    case Op::FullBlockScan:
    case Op::MetadataTraversal:
      break;
  }

  return mismatch.str();
}

}  // namespace umb::kv
