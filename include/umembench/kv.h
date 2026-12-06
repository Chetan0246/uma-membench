#pragma once

// KV-shaped workload model (UMA-KVScope groundwork).
//
// This module characterizes the *memory behaviour* of KV-cache style operations over
// synthetic, configurable buffers. It is not an inference engine and it does not
// claim to reproduce any real model's behaviour: see docs/kv_workload_model.md.
//
// Layout (defined exhaustively in docs/kv_workload_model.md §2):
//
//   pool[layer][block][token_in_block][kv_head][head_dim]   (row-major, little-endian)
//   metadata[block]      = 16 bytes: score:f32 token_count:u16 flags:u16 reserved:u32
//   scores[block]        = f32         (separate array, written by block scoring)
//   order[block]         = u32         (access order: sequential / strided / seeded permutation)
//
// where block = layer * blocks_per_layer + block_in_layer, and the pool is a single
// contiguous allocation so that "the working set" is one measurable region.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "umembench/config.h"
#include "umembench/serialize.h"

namespace umb::kv {

/// Storage format of the KV pool. FP16 is an *IEEE binary16 storage* format with
/// software conversion and FP32 arithmetic — see the doc for why that distinction
/// matters for a memory-characterisation tool.
enum class DType { Fp32, Fp16 };

/// FP16 decode strategy for the kernels.
///
/// `Auto` resolves to `F16c` when the build has `__F16C__`+`__AVX2__` (true for
/// `-march=x86-64-v3`), else `Scalar`. The *conversion itself is exact either way*
/// (binary16 has an exact float32 representation), so the two modes produce bitwise
/// identical decoded values; only the accumulation order in `scoring` differs, because
/// the F16C path uses 8-wide fused multiply-add. The scalar decoder is never removed:
/// it is what the single-threaded reference uses.
enum class Fp16Conv { Auto, F16c, Scalar };

std::string_view to_string(Fp16Conv conv);
bool parse_fp16_conv(std::string_view text, Fp16Conv& out);
/// True when this binary contains the vectorised path.
bool fp16_f16c_available();
/// Auto -> F16c (if available) or Scalar. Never returns Auto.
Fp16Conv resolve_fp16_conv(Fp16Conv conv);

std::string_view to_string(DType dtype);
bool parse_dtype(std::string_view text, DType& out);
std::uint32_t element_bytes(DType dtype);

/// The seven KV operations this module implements.
enum class Op {
  FullBlockScan,       // read every block, order-independent checksum
  BlockScoring,        // read every block, write one score per block
  TopKSelection,       // read scores + metadata, write the selected block ids
  GatherBlocks,        // copy the selected blocks into a compact destination
  CopyCompact,         // like gather, plus block-table/metadata compaction
  QuantDequant,        // per-block symmetric int8 quantize + dequantize
  MetadataTraversal,   // walk the metadata array and accumulate selected entries
};

std::string_view to_string(Op op);
std::string_view cli_name(Op op);
bool parse_op(std::string_view text, Op& out);

/// Block visit order. Applies to the ops that walk blocks (scan, scoring, gather,
/// compaction, metadata traversal); selection always sorts by score.
enum class Access { Sequential, Strided, Random };

std::string_view to_string(Access access);
bool parse_access(std::string_view text, Access& out);

/// Shapes of a synthetic KV cache. Every field is a real, settable parameter; the
/// derived values are computed, never assumed.
struct Geometry {
  std::uint64_t tokens = 4096;     // tokens per layer (sequence length)
  std::uint32_t layers = 32;       // transformer layers holding a KV cache
  std::uint32_t kv_heads = 8;      // KV heads per layer (GQA-aware, no MHA assumption)
  std::uint32_t head_dim = 128;    // elements per head
  DType dtype = DType::Fp16;
  std::uint32_t block_tokens = 16;  // tokens per paged block

  std::uint64_t blocks_per_layer() const;
  std::uint64_t blocks() const;
  std::uint64_t elements_per_block() const;
  std::uint64_t elements() const;      // whole pool
  std::uint64_t block_bytes() const;   // one block's KV data
  std::uint64_t pool_bytes() const;    // KV data only
  std::uint64_t metadata_bytes() const;  // blocks * 16
  std::uint64_t score_bytes() const;     // blocks * 4
  std::uint64_t order_bytes() const;     // blocks * 4
  std::uint64_t tokens_total() const;    // tokens * layers (tokens held across layers)
};

/// Which bytes an operation must move, before replicas/temporaries are added.
struct Traffic {
  std::uint64_t useful_bytes = 0;  // bytes the operation logically reads/writes
  std::uint64_t total_bytes = 0;   // bytes this implementation actually moves
  std::uint64_t elements = 0;      // element visits (for rate-per-element metrics)
  std::uint64_t blocks = 0;        // block visits
};

/// A fully-resolved workload description.
struct Spec {
  Op op = Op::FullBlockScan;
  Geometry geometry;
  Access access = Access::Sequential;
  std::uint32_t stride_blocks = 1;   // for Access::Strided
  double selection_ratio = 0.05;     // used when selected_blocks == 0
  std::uint64_t selected_blocks = 0; // 0 => derive from selection_ratio
  /// Selectivity as a fraction of blocks: k = max(1, round(selectivity * blocks)).
  /// Takes precedence over `selection_ratio` when > 0; this is the parameter the sweep
  /// flags drive, so `--selectivity` and `--sweep-selectivity` mean the same thing.
  double selectivity = 0.0;
  int threads = 0;                   // 0 => all allowed CPUs
  int warmup = 3;
  int repetitions = 10;
  std::uint64_t seed = 12345;
  std::uint64_t max_size_bytes = kDefaultMaxSizeBytes;
  bool validate = true;  // run the reference implementation and compare
  Fp16Conv fp16_conv = Fp16Conv::Auto;  // resolved before running, recorded in metadata
  PinPolicy pin = PinPolicy::None;      // worker affinity, recorded in metadata
  /// Vulkan backend only: zero-copy mapping or explicit staged copies.
  GpuMemoryMode gpu_memory = GpuMemoryMode::ZeroCopy;
  /// Execution engine. Vulkan supports scan/scoring/gather/compact/quant; topk and
  /// metadata are refused with exit code 3 rather than faked.
  Backend backend = Backend::Cpu;
  /// -1 = rank devices automatically (integrated first). >= 0 selects that Vulkan device
  /// index explicitly, and fails when it does not exist or has no compute queue.
  int vulkan_device_index = -1;
  std::string label;     // profile name, used in the experiment id

  /// Resolved number of selected blocks (>= 1, <= blocks()).
  std::uint64_t selected() const;
  /// Threads this spec will actually use (0 => all allowed CPUs).
  int effective_threads(int allowed_cpus) const;
  /// Bytes this spec must be able to allocate (pool + per-op temporaries).
  std::uint64_t required_bytes() const;
};

/// Rejects impossible shapes/selections and records anything implied. Throws
/// umb::Error{Config}.
void validate(Spec& spec, const std::string& where = "kv");

/// Traffic accounting, defined per operation in docs/kv_workload_model.md §4 and
/// implemented in one place so the docs, the metrics and the tests cannot disagree.
Traffic expected_traffic(const Spec& spec);

// ---------------------------------------------------------------------------
// Element access (storage-format aware)
// ---------------------------------------------------------------------------
// FP16 <-> FP32 with round-to-nearest-even, implemented in software so the storage
// format is explicit and testable rather than a compiler intrinsic.
std::uint16_t float_to_half(float value);
float half_to_float(std::uint16_t value);

/// Decodes `n` consecutive binary16 values into `dst`.
/// `Scalar` calls `half_to_float` per element (the reference decoder); `F16c` uses
/// `_mm256_cvtph_ps` eight at a time when compiled with F16C+AVX2. Both are exact.
void half_to_float_batch(const std::uint16_t* src, float* dst, std::size_t n,
                         Fp16Conv conv);

/// Element i of `region` (region must hold at least (i+1) * element_bytes bytes).
float load_element(const std::byte* region, std::uint64_t index, DType dtype);
void store_element(std::byte* region, std::uint64_t index, DType dtype, float value);

/// Deterministic synthetic content in [-1, 1). Identical on every machine.
float synthetic_value(std::uint64_t seed, std::uint64_t index);
void fill_pool(std::byte* pool, std::uint64_t elements, DType dtype, std::uint64_t seed);

// ---------------------------------------------------------------------------
// Int8 symmetric quantization (intermediate format for QuantDequant)
// ---------------------------------------------------------------------------
struct QuantResult {
  float scale = 0.0f;
  float max_abs_error = 0.0f;
  double mean_abs_error = 0.0;
  std::uint64_t elements = 0;
};

/// Quantizes `count` elements with a symmetric per-block scale (absmax/127), then
/// dequantizes into `out` (FP32). `scratch_q` must hold `count` int8 values.
/// `conv` only selects how source elements are decoded; the quantization arithmetic is
/// identical in both modes, so outputs are bitwise identical.
QuantResult quantize_dequantize_block(const std::byte* src, std::uint64_t src_element_offset,
                                      DType src_dtype, std::uint64_t count, std::int8_t* scratch_q,
                                      float* out, Fp16Conv conv = Fp16Conv::Auto);

// ---------------------------------------------------------------------------
// Top-k selection
// ---------------------------------------------------------------------------
/// Deterministic top-k over block scores: higher score first; equal scores are
/// broken by the lower block index. NaN scores are rejected (ordering NaN is not
/// defined and would make the result unverifiable).
///
/// Returns `min(k, blocks)` indices in ranked order.
std::vector<std::uint32_t> select_topk(const float* scores, std::uint64_t blocks, std::uint64_t k);

/// Reference selection used to validate `select_topk` (full sort, same rule).
std::vector<std::uint32_t> select_topk_reference(const float* scores, std::uint64_t blocks,
                                                std::uint64_t k);

/// Access order over blocks, materialised as an index array.
struct BlockOrder {
  std::vector<std::uint32_t> order;  // order[position] = block index
  std::uint64_t blocks = 0;
};
BlockOrder build_block_order(const Spec& spec);

// ---------------------------------------------------------------------------
// Metadata records
// ---------------------------------------------------------------------------
struct BlockMeta {
  float score = 0.0f;
  std::uint16_t token_count = 0;
  std::uint16_t flags = 0;
  std::uint32_t reserved = 0;
};

constexpr std::uint64_t kMetaBytes = 16;
constexpr std::uint16_t kFlagSelected = 0x0001;
constexpr std::uint16_t kFlagCompacted = 0x0002;

BlockMeta load_meta(const std::byte* metadata, std::uint64_t block);
void store_meta(std::byte* metadata, std::uint64_t block, const BlockMeta& meta);

// ---------------------------------------------------------------------------
// Operation execution
// ---------------------------------------------------------------------------
/// Result of one pass of an operation, used for validation and for op-specific
/// metrics (quantization error, tie counts, bytes actually moved).
struct OpOutcome {
  std::uint64_t checksum = 0;        // order-independent fold (scan / metadata)
  std::uint64_t blocks_visited = 0;
  std::uint64_t elements_visited = 0;
  std::uint64_t selected = 0;
  std::uint64_t ties_resolved = 0;   // top-k: selections decided by the index rule
  QuantResult quant;
};

/// Buffers an operation needs. Owned by the driver; kernels never allocate.
/// Inputs (pool, metadata, scores, order) are shared between the run and its
/// reference; every output has a second set so the two can be compared bitwise.
struct Workspace {
  // inputs
  std::byte* pool = nullptr;
  std::uint64_t pool_bytes = 0;
  std::byte* metadata = nullptr;
  std::byte* scores = nullptr;  // float array (block scores)
  std::vector<std::uint32_t> order;     // access order over blocks
  std::vector<std::uint32_t> selected;  // selected block ids in ranked order

  // outputs of the measured run
  std::byte* dst = nullptr;       // gather/compaction destination (k * block_bytes)
  std::byte* dst_meta = nullptr;  // compaction destination metadata (k * 16)
  std::int8_t* quant_i8 = nullptr;
  float* quant_out = nullptr;

  // outputs of the reference run (same shapes)
  std::byte* ref_scores = nullptr;
  std::byte* ref_dst = nullptr;
  std::byte* ref_dst_meta = nullptr;
  std::int8_t* ref_quant_i8 = nullptr;
  float* ref_quant_out = nullptr;
  std::vector<std::uint32_t> ref_selected;
};

/// One worker's contribution. Reductions are merged order-independently (XOR /
/// sum), so a slice result is valid on its own.
struct SliceResult {
  std::uint64_t checksum = 0;
  std::uint64_t blocks = 0;
  std::uint64_t elements = 0;
  std::uint64_t selected = 0;
  std::uint64_t ties = 0;
  // Quantization accounting is kept as raw sums so slices can be merged without
  // double-averaging (the earlier version multiplied an already-averaged value).
  double quant_error_sum = 0.0;     // sum of |error| over quantized elements
  double quant_scale_sum = 0.0;     // sum of per-block scales
  float quant_max_error = 0.0f;
  std::uint64_t quant_elements = 0;
  std::uint64_t quant_blocks = 0;
};

/// Executes work-list positions [begin, end) of one operation. `reference` selects
/// the reference output buffers and the naive algorithm.
SliceResult run_op_slice(const Spec& spec, Workspace& ws, std::uint64_t begin, std::uint64_t end,
                         bool reference);

/// Runs one pass of `spec.op` over `ws`, using up to `threads` workers. Must be
/// deterministic for a given spec: results never depend on the thread count.
/// (Top-k selection is serial by nature; `threads` is recorded but not used there.)
OpOutcome run_op(const Spec& spec, Workspace& ws, int threads);

/// Single-threaded naive implementation used as the correctness reference.
OpOutcome run_op_reference(const Spec& spec, Workspace& ws);

/// Compares the measured outputs with the reference outputs for the fields that
/// matter for the op. Returns an empty string on success, otherwise a description.
std::string compare_outcomes(const Spec& spec, const OpOutcome& got, const OpOutcome& expected,
                             Workspace& ws);

// ---------------------------------------------------------------------------
// Workload profiles (JSON)
// ---------------------------------------------------------------------------
/// Loads a spec from a JSON workload profile (see docs/kv_workload_model.md §6).
/// Only this reader touches JSON; no measured path ever parses it.
Spec load_profile_json(const std::string& path);

/// One line of `<out>/kv-sweep-summary.csv`.
struct KvRunSummary {
  std::string experiment_id, op, backend, pin, fp16_conv;
  std::uint64_t tokens = 0, pool_bytes = 0, k_blocks = 0;
  double selectivity = 0.0;
  int threads = 0;
  double median_ms = 0.0, iqr_ms = 0.0, cv = 0.0, useful_gbps = 0.0, total_gbps = 0.0;
};

/// Sweep description: one run per (tokens, selectivity) combination.
struct KvSweepPlan {
  Spec base;                        // op/dtype/access/threads/pin/conv/protocol/limits
  std::vector<std::uint64_t> tokens;       // empty => base.geometry.tokens
  std::vector<double> selectivities;       // empty => base.selectivity (or selection_ratio)
  std::string out_dir = "results";
  bool force = false;
};

/// Runs the sweep, skipping (with a message) any combination that would exceed the memory
/// budget, and writes `<out>/kv-sweep-summary.csv`. Returns 0 on success.
int run_kv_sweep(const KvSweepPlan& plan);

/// Renders a spec as the same JSON schema (used by --print-profile / tests).
std::string spec_to_json(const Spec& spec);

/// Traffic definition sentence for the op, stored in metadata so a result explains
/// itself (mirrors the CPU workload behaviour).
std::string traffic_definition(Op op);

// ---------------------------------------------------------------------------
// Vulkan execution of KV operations (M5.3)
// ---------------------------------------------------------------------------
/// True for the five operations that have a GPU kernel (scan, scoring, gather, compact,
/// quant). `topk` and `metadata` are refused on the GPU and run on the CPU instead.
bool kv_gpu_supports(Op op);

struct GpuRepTiming {
  double e2e_ms = 0.0;      // host clock around submit..fence
  double kernel_ms = -1.0;  // device timestamps; -1 when the device cannot time a dispatch
  double transfer_ms = -1.0;  // staged mode: H2D + D2H; 0 for zero-copy
};

/// One GPU pass: per-repetition timings plus the scan fold (0 for other ops).
struct GpuKvPass {
  std::vector<GpuRepTiming> reps;
  std::uint64_t checksum = 0;
  // What the device actually used, recorded in metadata.gpu so a staged run can never be
  // mistaken for a zero-copy one.
  std::string memory_mode;
  std::string memory_type_flags;
  std::uint32_t heap_index = 0;
  bool timestamp_supported = false;
  float timestamp_period_ns = 0.0f;
  std::uint32_t timestamp_valid_bits = 0;
};

/// Runs `total_reps` repetitions of the operation on the device. Inputs are read from and
/// outputs written back into `ws`, so the CPU reference can verify them afterwards.
GpuKvPass run_kv_op_gpu(const Spec& spec, Workspace& ws, int total_reps,
                        const struct PassGates* gates = nullptr, int warmup = 0);

/// Compares the GPU outputs now held in `ws` against the CPU reference buffers
/// (`ws.ref_*`) and the reference outcome. Empty string on success.
std::string verify_gpu_against_reference(const Spec& spec, Workspace& ws, std::uint64_t checksum,
                                         const OpOutcome& reference);

// ---------------------------------------------------------------------------
// Experiment driver
// ---------------------------------------------------------------------------
/// Hooks the contention driver uses to release the KV stream into the same measured
/// window as the aggressor stream: `warmup` fires before the first repetition and
/// `measured` before the first measured one (same two-gate design as the CPU/GPU
/// backends). Both are called from the measuring thread.
struct PassGates {
  std::function<void()> warmup;
  std::function<void()> measured;
};

/// Runs one KV experiment: allocation/initialisation separated from the measured
/// repetitions, reference validation, raw rows, metadata and statistics. Returns a
/// process exit code and throws umb::Error on failure.
/// `summary` (optional) receives the per-run medians for the sweep CSV.
int run_kv_experiment(Spec spec, const std::string& out_dir, bool force,
                      KvRunSummary* summary = nullptr);

/// Runs the same pass as `run_kv_experiment` but writes nothing: the caller (the UMA
/// contention driver) serialises one merged experiment per condition. `outcome` and
/// `cfg` receive exactly what would have been written. Throws
/// umb::Error{Verification} on a reference mismatch, i.e. before anything is written.
int run_kv_pass(Spec spec, const PassGates* gates, RunOutcome& outcome, Config& cfg);

/// Human-readable summary of a spec, for --dry-run.
std::string describe_spec(const Spec& spec);

}  // namespace umb::kv
