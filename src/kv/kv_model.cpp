#include "umembench/kv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>
#include <thread>

#include "umembench/error.h"
#include "umembench/workload.h"

namespace umb::kv {
namespace {

std::string lower_trim(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    if (std::isspace(c)) continue;
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// vocabulary
// ---------------------------------------------------------------------------
std::string_view to_string(DType dtype) {
  switch (dtype) {
    case DType::Fp32: return "fp32";
    case DType::Fp16: return "fp16";
  }
  return "unknown";
}

bool parse_dtype(std::string_view text, DType& out) {
  const std::string v = lower_trim(text);
  if (v == "fp32" || v == "f32" || v == "float32") { out = DType::Fp32; return true; }
  if (v == "fp16" || v == "f16" || v == "half" || v == "float16") { out = DType::Fp16; return true; }
  return false;
}

std::uint32_t element_bytes(DType dtype) { return dtype == DType::Fp16 ? 2u : 4u; }

std::string_view to_string(Op op) {
  switch (op) {
    case Op::FullBlockScan: return "full_block_scan";
    case Op::BlockScoring: return "block_scoring";
    case Op::TopKSelection: return "topk_selection";
    case Op::GatherBlocks: return "gather_blocks";
    case Op::CopyCompact: return "copy_compact";
    case Op::QuantDequant: return "quant_dequant";
    case Op::MetadataTraversal: return "metadata_traversal";
  }
  return "unknown";
}

std::string_view cli_name(Op op) {
  switch (op) {
    case Op::FullBlockScan: return "scan";
    case Op::BlockScoring: return "scoring";
    case Op::TopKSelection: return "topk";
    case Op::GatherBlocks: return "gather";
    case Op::CopyCompact: return "compact";
    case Op::QuantDequant: return "quant";
    case Op::MetadataTraversal: return "metadata";
  }
  return "unknown";
}

bool parse_op(std::string_view text, Op& out) {
  const std::string v = lower_trim(text);
  if (v == "scan" || v == "full_block_scan" || v == "kv_full_block_scan") {
    out = Op::FullBlockScan;
    return true;
  }
  if (v == "scoring" || v == "score" || v == "block_scoring") { out = Op::BlockScoring; return true; }
  if (v == "topk" || v == "top_k" || v == "topk_selection") { out = Op::TopKSelection; return true; }
  if (v == "gather" || v == "gather_blocks") { out = Op::GatherBlocks; return true; }
  if (v == "compact" || v == "copy_compact" || v == "compaction") { out = Op::CopyCompact; return true; }
  if (v == "quant" || v == "quant_dequant" || v == "quantize") { out = Op::QuantDequant; return true; }
  if (v == "metadata" || v == "metadata_traversal") { out = Op::MetadataTraversal; return true; }
  return false;
}

std::string_view to_string(Access access) {
  switch (access) {
    case Access::Sequential: return "sequential";
    case Access::Strided: return "strided";
    case Access::Random: return "random";
  }
  return "unknown";
}

bool parse_access(std::string_view text, Access& out) {
  const std::string v = lower_trim(text);
  if (v == "sequential" || v == "seq") { out = Access::Sequential; return true; }
  if (v == "strided" || v == "stride") { out = Access::Strided; return true; }
  if (v == "random" || v == "rand") { out = Access::Random; return true; }
  return false;
}

// ---------------------------------------------------------------------------
// geometry
// ---------------------------------------------------------------------------
std::uint64_t Geometry::blocks_per_layer() const {
  if (block_tokens == 0) return 0;
  return (tokens + block_tokens - 1) / block_tokens;
}

std::uint64_t Geometry::blocks() const { return blocks_per_layer() * layers; }

std::uint64_t Geometry::elements_per_block() const {
  return static_cast<std::uint64_t>(block_tokens) * kv_heads * head_dim;
}

std::uint64_t Geometry::elements() const { return blocks() * elements_per_block(); }

std::uint64_t Geometry::block_bytes() const { return elements_per_block() * element_bytes(dtype); }

std::uint64_t Geometry::pool_bytes() const { return elements() * element_bytes(dtype); }

std::uint64_t Geometry::metadata_bytes() const { return blocks() * kMetaBytes; }

std::uint64_t Geometry::score_bytes() const { return blocks() * sizeof(float); }

std::uint64_t Geometry::order_bytes() const { return blocks() * sizeof(std::uint32_t); }

std::uint64_t Geometry::tokens_total() const { return tokens * layers; }

// ---------------------------------------------------------------------------
// spec resolution / validation
// ---------------------------------------------------------------------------
std::uint64_t Spec::selected() const {
  const std::uint64_t blocks = geometry.blocks();
  if (blocks == 0) return 0;
  if (selected_blocks != 0) return std::min(selected_blocks, blocks);
  if (selectivity > 0.0) {
    // Documented sweep rule: k = max(1, round(selectivity * blocks)).
    const auto k = static_cast<std::uint64_t>(
        std::llround(selectivity * static_cast<double>(blocks)));
    return std::clamp<std::uint64_t>(k, 1, blocks);
  }
  if (selection_ratio <= 0.0) return 0;
  const auto derived = static_cast<std::uint64_t>(
      std::ceil(selection_ratio * static_cast<double>(blocks)));
  return std::clamp<std::uint64_t>(derived, 1, blocks);
}

int Spec::effective_threads(int allowed_cpus) const {
  if (threads > 0) return threads;
  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int n = std::min(allowed_cpus > 0 ? allowed_cpus : hw, hw);
  return n > 0 ? n : 1;
}

std::uint64_t Spec::required_bytes() const {
  const Geometry& g = geometry;
  const std::uint64_t k = selected();
  std::uint64_t total = g.pool_bytes() + g.metadata_bytes() + g.score_bytes() + g.order_bytes();
  total += k * sizeof(std::uint32_t);  // selected index array

  // Per-operation temporaries. When validation is enabled the reference needs its own
  // copy of each output, so the temporaries are counted twice. This keeps the memory
  // budget honest: `validate = true` really does cost more.
  std::uint64_t temporaries = 0;
  switch (op) {
    case Op::GatherBlocks:
    case Op::CopyCompact:
      temporaries += k * g.block_bytes();
      if (op == Op::CopyCompact) temporaries += k * kMetaBytes;
      break;
    case Op::QuantDequant: {
      const std::uint64_t n = k * g.elements_per_block();
      temporaries += n * sizeof(std::int8_t);  // quantized intermediate
      temporaries += n * sizeof(float);        // dequantized output
      break;
    }
    case Op::BlockScoring:
      temporaries += g.score_bytes();  // reference scores
      break;
    default:
      break;
  }
  total += validate ? 2 * temporaries : temporaries;
  return total + (64ull << 10);  // slack for indices/metadata bookkeeping
}

void validate(Spec& spec, const std::string& where) {
  const Geometry& g = spec.geometry;
  auto fail = [&where](const std::string& msg) {
    throw Error(ErrorCode::Config, where + ": " + msg);
  };

  if (g.tokens == 0) fail("tokens must be >= 1");
  if (g.layers == 0) fail("layers must be >= 1");
  if (g.kv_heads == 0) fail("kv_heads must be >= 1");
  if (g.head_dim == 0) fail("head_dim must be >= 1");
  if (g.block_tokens == 0) fail("block_tokens must be >= 1");
  if (g.block_tokens > g.tokens) {
    fail("block_tokens (" + std::to_string(g.block_tokens) + ") must not exceed tokens (" +
         std::to_string(g.tokens) + ")");
  }
  if (spec.threads < 0) fail("threads must be >= 0 (0 = all allowed CPUs)");
  if (spec.warmup < 0) fail("warmup must be >= 0");
  if (spec.repetitions < 2) fail("repetitions must be >= 2 (a standard deviation needs two samples)");
  if (spec.access == Access::Strided && spec.stride_blocks == 0) {
    fail("stride_blocks must be >= 1 for strided access");
  }
  if (spec.selection_ratio < 0.0 || spec.selection_ratio > 1.0) {
    fail("selection_ratio must be within [0, 1]");
  }
  if (spec.selectivity < 0.0 || spec.selectivity > 1.0) {
    fail("selectivity must be within (0, 1]");
  }

  const std::uint64_t blocks = g.blocks();
  if (spec.selected_blocks > blocks) {
    fail("selected_blocks (" + std::to_string(spec.selected_blocks) +
         ") exceeds the number of blocks (" + std::to_string(blocks) + ")");
  }
  if (blocks == 0) fail("geometry yields zero blocks");

  // Ops that need a selection must end up with k >= 1.
  const bool needs_selection = spec.op == Op::TopKSelection || spec.op == Op::GatherBlocks ||
                              spec.op == Op::CopyCompact || spec.op == Op::QuantDequant;
  if (spec.op == Op::QuantDequant && spec.geometry.elements_per_block() % 4 != 0) {
    // The kernel packs four int8 values per 32-bit word, so a block must hold a multiple
    // of four elements; otherwise the tail would be silently dropped and the run would
    // fail with a kernel mismatch instead of a configuration error.
    fail("quant_dequant needs (block_tokens * kv_heads * head_dim) to be a multiple of 4, got " +
         std::to_string(spec.geometry.elements_per_block()));
  }
  if (needs_selection && spec.selected() == 0) {
    fail(std::string("operation '") + std::string(cli_name(spec.op)) +
         "' needs at least one selected block; set selected_blocks or selection_ratio > 0");
  }

  const std::uint64_t required = spec.required_bytes();
  if (required > spec.max_size_bytes) {
    fail("this workload requires " + human_bytes(required) + " but the memory budget is " +
         human_bytes(spec.max_size_bytes) +
         " (raise --max-size deliberately, or shrink tokens/layers/selected blocks)");
  }
}

// ---------------------------------------------------------------------------
// traffic accounting (single source of truth for docs, metrics and tests)
// ---------------------------------------------------------------------------
Traffic expected_traffic(const Spec& spec) {
  const Geometry& g = spec.geometry;
  const std::uint64_t blocks = g.blocks();
  const std::uint64_t k = spec.selected();
  const std::uint64_t eb = element_bytes(g.dtype);

  Traffic t;
  switch (spec.op) {
    case Op::FullBlockScan:
      t.useful_bytes = g.pool_bytes();
      t.total_bytes = t.useful_bytes;
      t.elements = g.elements();
      t.blocks = blocks;
      break;
    case Op::BlockScoring:
      t.useful_bytes = g.pool_bytes() + g.score_bytes();
      t.total_bytes = t.useful_bytes;
      t.elements = g.elements();
      t.blocks = blocks;
      break;
    case Op::TopKSelection:
      t.useful_bytes = g.score_bytes() + k * sizeof(std::uint32_t);
      t.total_bytes = t.useful_bytes;
      t.elements = blocks;  // one score read per block
      t.blocks = blocks;
      break;
    case Op::GatherBlocks:
      t.useful_bytes = 2 * k * g.block_bytes();
      t.total_bytes = t.useful_bytes;
      t.elements = k * g.elements_per_block();
      t.blocks = k;
      break;
    case Op::CopyCompact:
      t.useful_bytes = 2 * k * g.block_bytes() + 2 * k * kMetaBytes;
      t.total_bytes = t.useful_bytes;
      t.elements = k * g.elements_per_block();
      t.blocks = k;
      break;
    case Op::QuantDequant: {
      const std::uint64_t n = k * g.elements_per_block();
      t.useful_bytes = n * eb + n * sizeof(float);  // read storage + write FP32 result
      t.total_bytes = t.useful_bytes + 2 * n;       // + int8 write + int8 read
      t.elements = n;
      t.blocks = k;
      break;
    }
    case Op::MetadataTraversal:
      t.useful_bytes = blocks * kMetaBytes;
      t.total_bytes = t.useful_bytes;
      t.elements = blocks;
      t.blocks = blocks;
      break;
  }
  return t;
}

std::string traffic_definition(Op op) {
  switch (op) {
    case Op::FullBlockScan:
      return "useful = total = pool_bytes: every element read exactly once; the reduction "
             "is an XOR over element bit patterns, so it is independent of visit order.";
    case Op::BlockScoring:
      return "useful = total = pool_bytes + blocks*4 B: every element read once, one f32 "
             "score written per block.";
    case Op::TopKSelection:
      return "useful = total = blocks*4 B (scores) + k*4 B (selection): the pool is not "
             "touched, so this operation is latency/metadata bound, not bandwidth bound.";
    case Op::GatherBlocks:
      return "useful = total = 2 * k * block_bytes: k selected blocks are read and written "
             "into a contiguous destination (one read + one write per element).";
    case Op::CopyCompact:
      return "useful = total = 2*k*block_bytes + 2*k*16 B (metadata read + rewritten block "
             "table for the compacted layout).";
    case Op::QuantDequant: {
      return "useful = n*elem_bytes (source read) + n*4 B (FP32 result write); "
             "total = useful + 2*n (int8 intermediate written then read). The gap between "
             "useful and total is exactly the quantized intermediate.";
    }
    case Op::MetadataTraversal:
      return "useful = total = blocks*16 B: only the metadata array is read (16 B per "
             "block), never the KV data itself.";
  }
  return "";
}

// ---------------------------------------------------------------------------
// metadata records
// ---------------------------------------------------------------------------
BlockMeta load_meta(const std::byte* metadata, std::uint64_t block) {
  BlockMeta meta;
  std::uint16_t token_count = 0;
  std::uint16_t flags = 0;
  std::uint32_t reserved = 0;
  float score = 0.0f;
  const std::byte* p = metadata + block * kMetaBytes;
  std::memcpy(&score, p + 0, 4);
  std::memcpy(&token_count, p + 4, 2);
  std::memcpy(&flags, p + 6, 2);
  std::memcpy(&reserved, p + 8, 4);
  meta.score = score;
  meta.token_count = token_count;
  meta.flags = flags;
  meta.reserved = reserved;
  return meta;
}

void store_meta(std::byte* metadata, std::uint64_t block, const BlockMeta& meta) {
  std::byte* p = metadata + block * kMetaBytes;
  std::memcpy(p + 0, &meta.score, 4);
  std::memcpy(p + 4, &meta.token_count, 2);
  std::memcpy(p + 6, &meta.flags, 2);
  std::memcpy(p + 8, &meta.reserved, 4);
}

// ---------------------------------------------------------------------------
// top-k
// ---------------------------------------------------------------------------
std::vector<std::uint32_t> select_topk(const float* scores, std::uint64_t blocks, std::uint64_t k) {
  if (blocks == 0 || k == 0) return {};
  for (std::uint64_t i = 0; i < blocks; ++i) {
    if (std::isnan(scores[i])) {
      throw Error(ErrorCode::Config, "top-k: score of block " + std::to_string(i) +
                                         " is NaN; ordering is undefined, so the selection "
                                         "would not be verifiable");
    }
  }
  const std::uint64_t take = std::min(k, blocks);
  std::vector<std::uint32_t> index(static_cast<std::size_t>(blocks));
  std::iota(index.begin(), index.end(), 0u);
  // Total order: score descending, then block index ascending. This makes the
  // result independent of the algorithm used to obtain it.
  const auto cmp = [scores](std::uint32_t a, std::uint32_t b) {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
  };
  std::partial_sort(index.begin(), index.begin() + static_cast<std::ptrdiff_t>(take), index.end(),
                    cmp);
  index.resize(static_cast<std::size_t>(take));
  return index;
}

std::vector<std::uint32_t> select_topk_reference(const float* scores, std::uint64_t blocks,
                                                std::uint64_t k) {
  if (blocks == 0 || k == 0) return {};
  std::vector<std::uint32_t> index(static_cast<std::size_t>(blocks));
  std::iota(index.begin(), index.end(), 0u);
  std::stable_sort(index.begin(), index.end(), [scores](std::uint32_t a, std::uint32_t b) {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
  });
  index.resize(static_cast<std::size_t>(std::min(k, blocks)));
  return index;
}

BlockOrder build_block_order(const Spec& spec) {
  const std::uint64_t blocks = spec.geometry.blocks();
  BlockOrder result;
  result.blocks = blocks;
  result.order.resize(static_cast<std::size_t>(blocks));
  if (spec.access == Access::Random) {
    // Reuse the engine's seeded Fisher-Yates so "random" means the same thing here
    // as in the CPU memory workloads.
    const Permutation perm = umb::build_permutation(blocks, spec.seed);
    std::copy(perm.order.begin(), perm.order.end(), result.order.begin());
    return result;
  }
  if (spec.access == Access::Sequential || spec.stride_blocks <= 1) {
    std::iota(result.order.begin(), result.order.end(), 0u);
    return result;
  }
  // Strided: visit multiples of the stride first, then the blocks that were skipped,
  // so every block is visited exactly once regardless of gcd(stride, blocks).
  std::vector<bool> seen(static_cast<std::size_t>(blocks), false);
  std::size_t pos = 0;
  for (std::uint64_t b = 0; b < blocks; b += spec.stride_blocks) {
    result.order[pos++] = static_cast<std::uint32_t>(b);
    seen[static_cast<std::size_t>(b)] = true;
  }
  for (std::uint64_t b = 0; b < blocks; ++b) {
    if (!seen[static_cast<std::size_t>(b)]) result.order[pos++] = static_cast<std::uint32_t>(b);
  }
  return result;
}

std::string describe_spec(const Spec& spec) {
  const Geometry& g = spec.geometry;
  std::ostringstream os;
  os << "operation     = " << to_string(spec.op) << " (" << cli_name(spec.op) << ")\n";
  os << "geometry      = tokens " << g.tokens << ", layers " << g.layers << ", kv_heads "
     << g.kv_heads << ", head_dim " << g.head_dim << ", dtype " << to_string(g.dtype)
     << ", block_tokens " << g.block_tokens << '\n';
  os << "blocks        = " << g.blocks() << " (" << g.blocks_per_layer() << " per layer)\n";
  os << "pool bytes    = " << g.pool_bytes() << " (" << human_bytes(g.pool_bytes()) << ")\n";
  os << "metadata      = " << g.metadata_bytes() << " B, scores " << g.score_bytes() << " B\n";
  os << "selection     = " << spec.selected() << " of " << g.blocks() << " blocks (ratio "
     << spec.selection_ratio << ")\n";
  os << "access        = " << to_string(spec.access);
  if (spec.access == Access::Strided) os << " (stride_blocks " << spec.stride_blocks << ")";
  os << '\n';
  os << "threads       = " << spec.threads << " (0 = all allowed CPUs)\n";
  os << "protocol      = " << spec.warmup << " warm-up + " << spec.repetitions
     << " measured repetitions\n";
  const Traffic t = expected_traffic(spec);
  os << "traffic       = useful " << t.useful_bytes << " B, total " << t.total_bytes << " B\n";
  os << "traffic def   = " << traffic_definition(spec.op) << '\n';
  os << "required      = " << human_bytes(spec.required_bytes()) << " (budget "
     << human_bytes(spec.max_size_bytes) << ")\n";
  os << "fp16 decode   = " << to_string(spec.fp16_conv) << " (resolve "
     << to_string(resolve_fp16_conv(spec.fp16_conv)) << "; F16C compiled in: "
     << (fp16_f16c_available() ? "yes" : "no") << ")\n";
  os << "validate      = " << (spec.validate ? "reference comparison enabled" : "DISABLED") << '\n';
  return os.str();
}

}  // namespace umb::kv
