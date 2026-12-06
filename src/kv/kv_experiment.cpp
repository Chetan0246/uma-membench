// KV workload driver: allocation, initialisation, reference validation, measured
// repetitions, then the standard result artefacts.
//
// Time is reported in phases, and never mixed:
//   prepare  : allocation, synthetic initialisation, access order, score/selection
//              precomputation, and the single-threaded reference run (`reference_ms`)
//   warmup   : discarded repetitions
//   measured : the operation under test
//   finalize : comparison against the reference (`verify_ms`)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <barrier>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../internal_util.h"
#include "../parallel_reps.h"
#include "umembench/affinity.h"
#include "umembench/backend.h"
#include "umembench/types.h"
#include "umembench/config.h"
#include "umembench/error.h"
#include "umembench/hardware.h"
#include "umembench/kv.h"
#include "umembench/serialize.h"
#include "umembench/thermal.h"
#include "umembench/timing.h"
#include "umembench/stats.h"
#include "umembench/types.h"
#include "umembench/workload.h"

namespace fs = std::filesystem;

namespace umb::kv {
namespace {

/// Owns every allocation for one experiment; frees on scope exit. Allocation
/// failures surface as umb::Error with the requested size (allocate_buffer).
struct Allocations {
  std::vector<Buffer> buffers;

  std::byte* take(std::uint64_t bytes) {
    if (bytes == 0) return nullptr;
    buffers.push_back(allocate_buffer(static_cast<std::size_t>(bytes)));
    return buffers.back().data;
  }
  std::uint64_t total() const {
    std::uint64_t sum = 0;
    for (const auto& b : buffers) sum += b.bytes;
    return sum;
  }
  ~Allocations() {
    for (auto& b : buffers) free_buffer(b);
  }
};

Workload workload_for(Op op) {
  switch (op) {
    case Op::FullBlockScan: return Workload::KvFullBlockScan;
    case Op::BlockScoring: return Workload::KvBlockScoring;
    case Op::TopKSelection: return Workload::KvTopKSelection;
    case Op::GatherBlocks: return Workload::KvGatherBlocks;
    case Op::CopyCompact: return Workload::KvCopyCompact;
    case Op::QuantDequant: return Workload::KvQuantDequant;
    case Op::MetadataTraversal: return Workload::KvMetadataTraversal;
  }
  return Workload::KvFullBlockScan;
}

Pattern pattern_for(Access access) {
  switch (access) {
    case Access::Sequential: return Pattern::Sequential;
    case Access::Strided: return Pattern::Stride;
    case Access::Random: return Pattern::Random;
  }
  return Pattern::Sequential;
}

/// Work-list length for one pass of the operation.
std::uint64_t work_items(const Spec& spec, const Workspace& ws) {
  switch (spec.op) {
    case Op::FullBlockScan:
    case Op::BlockScoring:
    case Op::TopKSelection:
    case Op::MetadataTraversal:
      return spec.geometry.blocks();
    default:
      return ws.selected.size();
  }
}

bool is_serial_op(Op op) { return op == Op::TopKSelection; }

/// Host-side quantization error of the GPU output. Decoding the pool is expensive, so it
/// is measured once per experiment and reused for every emitted repetition.
struct QuantError {
  float max_abs = 0.0f;
  double mean_abs = 0.0;
};

QuantError measure_quant_error(const Spec& spec, const Workspace& ws) {
  QuantError error;
  if (spec.op != Op::QuantDequant) return error;
  const std::uint64_t per_block = spec.geometry.elements_per_block();
  const std::uint64_t k = ws.selected.size();
  const std::uint64_t elements = k * per_block;
  double sum = 0.0;
  for (std::uint64_t i = 0; i < elements; ++i) {
    const std::uint64_t block = ws.selected[i / per_block];
    const float original =
        load_element(ws.pool, block * per_block + (i % per_block), spec.geometry.dtype);
    const float diff = std::fabs(ws.quant_out[i] - original);
    sum += static_cast<double>(diff);
    error.max_abs = std::max(error.max_abs, diff);
  }
  error.mean_abs = elements > 0 ? sum / static_cast<double>(elements) : 0.0;
  return error;
}

/// Metrics for one GPU repetition. Same names as the CPU path so the analysis layer can
/// compare them directly, plus the device-side split (kernel/e2e/transfer).
std::vector<Measurement> gpu_metrics(const Spec& spec, const Traffic& traffic,
                                     const GpuRepTiming& timing, const QuantError& quant_error) {
  const double e2e_ms = timing.e2e_ms > 0.0 ? timing.e2e_ms : 1e-9;
  std::vector<Measurement> metrics{
      Measurement{"effective_bandwidth_gbps",
                  static_cast<double>(traffic.useful_bytes) / e2e_ms / 1e6, "GB/s"},
      Measurement{"total_traffic_gbps",
                  static_cast<double>(traffic.total_bytes) / e2e_ms / 1e6, "GB/s"},
      Measurement{"elapsed_ms", timing.e2e_ms, "ms"},
      Measurement{"e2e_ms", timing.e2e_ms, "ms"},
      Measurement{"useful_bytes", static_cast<double>(traffic.useful_bytes), "B"},
      Measurement{"total_traffic_bytes", static_cast<double>(traffic.total_bytes), "B"},
      Measurement{"elements", static_cast<double>(traffic.elements), "count"},
      Measurement{"blocks", static_cast<double>(traffic.blocks), "count"},
      Measurement{"transfer_ms", timing.transfer_ms >= 0.0 ? timing.transfer_ms : 0.0, "ms"},
  };
  if (timing.kernel_ms >= 0.0) {
    metrics.push_back(Measurement{"kernel_ms", timing.kernel_ms, "ms"});
    metrics.push_back(
        Measurement{"dispatch_overhead_ms", std::max(0.0, timing.e2e_ms - timing.kernel_ms), "ms"});
    if (traffic.useful_bytes > 0) {
      metrics.push_back(Measurement{"kernel_bandwidth_gbps",
                                    static_cast<double>(traffic.useful_bytes) /
                                        std::max(timing.kernel_ms, 1e-9) / 1e6,
                                    "GB/s"});
    }
  }
  if (spec.op == Op::QuantDequant) {
    metrics.push_back(Measurement{"max_abs_error", quant_error.max_abs, "unit"});
    metrics.push_back(Measurement{"mean_abs_error", quant_error.mean_abs, "unit"});
  }
  return metrics;
}

std::vector<Measurement> measured_metrics(const Spec& spec, const Traffic& traffic,
                                          double elapsed_s, const OpOutcome& outcome) {
  const double seconds = elapsed_s > 0.0 ? elapsed_s : 1e-12;
  std::vector<Measurement> metrics;
  metrics.push_back(Measurement{"effective_bandwidth_gbps",
                                static_cast<double>(traffic.useful_bytes) / seconds / 1e9, "GB/s"});
  metrics.push_back(Measurement{"total_traffic_gbps",
                                static_cast<double>(traffic.total_bytes) / seconds / 1e9, "GB/s"});
  metrics.push_back(Measurement{"elapsed_ms", elapsed_s * 1e3, "ms"});
  metrics.push_back(
      Measurement{"useful_bytes", static_cast<double>(traffic.useful_bytes), "B"});
  metrics.push_back(
      Measurement{"total_traffic_bytes", static_cast<double>(traffic.total_bytes), "B"});
  metrics.push_back(Measurement{"elements", static_cast<double>(outcome.elements_visited), "count"});
  metrics.push_back(Measurement{"blocks", static_cast<double>(outcome.blocks_visited), "count"});

  switch (spec.op) {
    case Op::TopKSelection:
      metrics.push_back(
          Measurement{"latency_us_per_selection", elapsed_s * 1e6, "us"});
      metrics.push_back(
          Measurement{"selected_blocks", static_cast<double>(outcome.selected), "count"});
      metrics.push_back(
          Measurement{"ties_resolved", static_cast<double>(outcome.ties_resolved), "count"});
      break;
    case Op::GatherBlocks:
    case Op::CopyCompact:
      metrics.push_back(
          Measurement{"selected_blocks", static_cast<double>(outcome.selected), "count"});
      break;
    case Op::QuantDequant:
      metrics.push_back(Measurement{"max_abs_error", outcome.quant.max_abs_error, "unit"});
      metrics.push_back(Measurement{"mean_abs_error", outcome.quant.mean_abs_error, "unit"});
      metrics.push_back(Measurement{"mean_block_scale", outcome.quant.scale, "unit"});
      break;
    case Op::MetadataTraversal:
      metrics.push_back(
          Measurement{"selected_blocks_visited", static_cast<double>(outcome.selected), "count"});
      break;
    default:
      break;
  }
  return metrics;
}

}  // namespace

namespace {

/// Experiment id implied by the spec (op, dtype, geometry, selection, pin, label).
std::string experiment_id_for(const Spec& spec) {
  const Geometry& g = spec.geometry;
  std::ostringstream id;
  id << "kv-" << cli_name(spec.op) << '-' << to_string(g.dtype) << '-' << g.tokens << "tok-"
     << g.block_tokens << "bt-" << g.layers << "L" << g.kv_heads << "H" << g.head_dim << "D";
  if (spec.backend == Backend::Vulkan) {
    id << "-vulkan-" << to_string(spec.gpu_memory);
  } else if (g.dtype == DType::Fp16) {
    id << '-' << to_string(spec.fp16_conv);
  }
  if (spec.selectivity > 0.0) {
    char sel[32];
    std::snprintf(sel, sizeof(sel), "-sel%.4g", spec.selectivity);
    id << sel;
  }
  if (spec.pin != PinPolicy::None) id << "-pin" << to_string(spec.pin);
  if (!spec.label.empty()) {
    id << '-' << internal::sanitize(spec.label);
  }
  return internal::sanitize(id.str());
}

/// Creates (or clears, with `force`) the experiment directory. Done before the pass so
/// a name collision fails fast instead of after minutes of measurement.
fs::path prepare_output_dir(const std::string& out_dir, const std::string& experiment_id,
                            bool force) {
  const fs::path dir = fs::path(out_dir) / experiment_id;
  std::error_code ec;
  if (fs::exists(dir, ec)) {
    if (!force) {
      throw Error(ErrorCode::Config, "output directory already exists: " + dir.string() +
                                         " (use --force to replace it)");
    }
    fs::remove_all(dir, ec);
    if (ec) throw Error(ErrorCode::Config, "cannot clear " + dir.string() + ": " + ec.message());
  }
  fs::create_directories(dir, ec);
  if (ec) throw Error(ErrorCode::Config, "cannot create " + dir.string() + ": " + ec.message());
  return dir;
}

/// One complete KV pass and everything that would be serialised for it.
struct PassOutput {
  RunOutcome outcome;
  Config cfg;
  HardwareSnapshot hw;
};

/// Allocation, initialisation, reference run, measured repetitions and verification.
/// Throws (before returning) on a reference mismatch, so no caller can serialise an
/// unverified result. Nothing is written here: the two public entry points decide that.
PassOutput execute_pass(Spec spec, const PassGates* gates, KvRunSummary* summary) {
  // Resolve the decode strategy once, so the reference and the measured kernels are
  // guaranteed to use the same one.
  spec.fp16_conv = resolve_fp16_conv(spec.fp16_conv);
  validate(spec);

  if (spec.backend == Backend::Vulkan && !kv_gpu_supports(spec.op)) {
    // topk and metadata are latency/metadata bound and have no GPU kernel. Refusing is
    // the documented M5 choice: no GPU number is fabricated for them.
    throw Error(ErrorCode::BackendUnavailable,
                std::string("kv backend 'vulkan' does not implement '") +
                    std::string(cli_name(spec.op)) +
                    "': that operation is CPU-executed (latency/metadata bound) in M5. "
                    "Supported on the GPU: scan, scoring, gather, compact, quant.");
  }
  const Geometry& g = spec.geometry;

  // ---- hardware + memory policy -----------------------------------------
  const HardwareSnapshot hw = discover_hardware();
  const std::uint64_t required = spec.required_bytes();
  if (hw.memory.available_bytes != 0) {
    const auto limit = static_cast<std::uint64_t>(
        static_cast<double>(hw.memory.available_bytes) * kAvailableMemoryFraction);
    if (required > limit) {
      throw Error(ErrorCode::Config,
                  "this KV workload requires " + human_bytes(required) + " but only " +
                      human_bytes(hw.memory.available_bytes) +
                      " is available; this tool refuses to use more than " +
                      std::to_string(static_cast<int>(kAvailableMemoryFraction * 100)) +
                      "% of it. Shrink tokens/layers/selected blocks or close applications.");
    }
  }

  const int allowed = internal::stoi_or(hw.allowed_cpus, hw.cpu.logical_cpus);
  const int workers = (spec.backend == Backend::Vulkan)
                          ? 1
                          : (is_serial_op(spec.op) ? 1 : std::max(1, spec.effective_threads(allowed)));
  const PinPlan pin_plan = plan_pinning(spec.pin, workers);
  std::vector<int> observed_cpus(static_cast<std::size_t>(workers), -1);

  // ---- experiment identity ----------------------------------------------
  std::ostringstream id;
  id << "kv-" << cli_name(spec.op) << '-' << to_string(g.dtype) << '-' << g.tokens << "tok-"
     << g.block_tokens << "bt-" << g.layers << "L" << g.kv_heads << "H" << g.head_dim << "D";
  if (spec.backend == Backend::Vulkan) {
    id << "-vulkan-" << to_string(spec.gpu_memory);
  } else if (g.dtype == DType::Fp16) {
    id << '-' << to_string(spec.fp16_conv);
  }
  if (spec.selectivity > 0.0) {
    char sel[32];
    std::snprintf(sel, sizeof(sel), "-sel%.4g", spec.selectivity);
    id << sel;
  }
  if (spec.pin != PinPolicy::None) id << "-pin" << to_string(spec.pin);
  if (!spec.label.empty()) {
    id << '-' << internal::sanitize(spec.label);
  }
  const std::string experiment_id = experiment_id_for(spec);

  const ScopedTimer wall;

  // ---- allocation --------------------------------------------------------
  Allocations alloc;
  Workspace ws;
  const ScopedTimer alloc_timer;
  ws.pool = alloc.take(g.pool_bytes());
  ws.pool_bytes = g.pool_bytes();
  ws.metadata = alloc.take(g.metadata_bytes());
  ws.scores = alloc.take(g.score_bytes());
  ws.ref_scores = alloc.take(g.score_bytes());
  if (spec.op == Op::GatherBlocks || spec.op == Op::CopyCompact) {
    const std::uint64_t bytes = spec.selected() * g.block_bytes();
    ws.dst = alloc.take(bytes);
    ws.ref_dst = alloc.take(bytes);
    if (spec.op == Op::CopyCompact) {
      const std::uint64_t meta = spec.selected() * kMetaBytes;
      ws.dst_meta = alloc.take(meta);
      ws.ref_dst_meta = alloc.take(meta);
    }
  }
  if (spec.op == Op::QuantDequant) {
    const std::uint64_t n = spec.selected() * g.elements_per_block();
    ws.quant_i8 = reinterpret_cast<std::int8_t*>(alloc.take(n));
    ws.quant_out = reinterpret_cast<float*>(alloc.take(n * sizeof(float)));
    ws.ref_quant_i8 = reinterpret_cast<std::int8_t*>(alloc.take(n));
    ws.ref_quant_out = reinterpret_cast<float*>(alloc.take(n * sizeof(float)));
  }
  const double alloc_ms = alloc_timer.elapsed_s() * 1e3;

  // ---- initialisation (synthetic content, order, scores, selection) ------
  const ScopedTimer init_timer;
  fill_pool(ws.pool, g.elements(), g.dtype, spec.seed);

  // Metadata: one 16-byte record per block. token_count reflects the real number of
  // tokens in that block (the last block of a layer may be partially filled); the
  // padding bytes of a partial block exist in the pool but are never used by a
  // reader that respects token_count.
  for (std::uint64_t block = 0; block < g.blocks(); ++block) {
    const std::uint64_t block_in_layer = block % g.blocks_per_layer();
    const std::uint64_t first_token = block_in_layer * g.block_tokens;
    const std::uint64_t remaining = g.tokens - std::min(g.tokens, first_token);
    BlockMeta meta;
    meta.token_count = static_cast<std::uint16_t>(std::min<std::uint64_t>(g.block_tokens, remaining));
    meta.flags = 0;
    meta.reserved = static_cast<std::uint32_t>(block_in_layer);
    store_meta(ws.metadata, block, meta);
  }

  const BlockOrder order = build_block_order(spec);
  ws.order = order.order;

  double selection_ms = 0.0;
  const bool needs_selection = spec.op == Op::TopKSelection || spec.op == Op::GatherBlocks ||
                              spec.op == Op::CopyCompact || spec.op == Op::QuantDequant;
  if (needs_selection) {
    // Scores are an input to selection, not part of the measured operation (except
    // for `scoring` itself), so they are produced here and the cost is reported.
    const ScopedTimer sel_timer;
    Spec scoring_spec;
    scoring_spec.op = Op::BlockScoring;
    scoring_spec.geometry = g;
    scoring_spec.access = Access::Sequential;
    scoring_spec.threads = workers;
    scoring_spec.warmup = 0;
    scoring_spec.repetitions = 2;
    scoring_spec.seed = spec.seed;
    scoring_spec.max_size_bytes = spec.max_size_bytes;
    scoring_spec.validate = false;
    (void)run_op(scoring_spec, ws, workers);
    ws.selected = select_topk(reinterpret_cast<const float*>(ws.scores), g.blocks(), spec.selected());
    for (const std::uint32_t block : ws.selected) {
      BlockMeta meta = load_meta(ws.metadata, block);
      meta.score = reinterpret_cast<const float*>(ws.scores)[block];
      meta.flags = static_cast<std::uint16_t>(meta.flags | kFlagSelected);
      store_meta(ws.metadata, block, meta);
    }
    selection_ms = sel_timer.elapsed_s() * 1e3;
  }
  const double init_ms = init_timer.elapsed_s() * 1e3;

  // ---- reference run (single-threaded, compared later) ------------------
  double reference_ms = -1.0;
  OpOutcome reference;
  if (spec.validate) {
    const ScopedTimer ref_timer;
    reference = run_op_reference(spec, ws);
    reference_ms = ref_timer.elapsed_s() * 1e3;
  }

  // ---- metadata plumbing -------------------------------------------------
  Config cfg;
  cfg.name = spec.label.empty() ? experiment_id : spec.label;
  cfg.experiment_id = experiment_id;
  cfg.out_dir.clear();  // filled by the caller that owns the directory
  cfg.backend = spec.backend;
  cfg.gpu_memory = spec.gpu_memory;
  cfg.workload = workload_for(spec.op);
  cfg.pattern = pattern_for(spec.access);
  cfg.working_set_bytes = g.pool_bytes();
  cfg.stride_bytes = std::max<std::uint64_t>(kAccessWidthBytes, g.block_bytes());
  cfg.threads = workers;
  cfg.warmup = spec.warmup;
  cfg.repetitions = spec.repetitions;
  cfg.seed = spec.seed;
  cfg.force = false;

  RunOutcome outcome;
  outcome.experiment_id = experiment_id;
  outcome.started_utc = now_utc_iso8601();
  outcome.has_contention = false;
  outcome.backend_requested = Backend::Cpu;
  outcome.backend_used = spec.backend;
  outcome.backend_detail = "kv module: host buffers, phased timing, reference validation";
  outcome.threads = workers;
  outcome.threads_note = is_serial_op(spec.op)
                             ? "top-k selection is serial by nature; thread count recorded but "
                               "the operation runs on one worker"
                             : "workers split the block work list; per-block work is serial";
  outcome.has_kv = true;
  outcome.kv.op = std::string(to_string(spec.op));
  outcome.kv.dtype = std::string(to_string(g.dtype));
  outcome.kv.access = std::string(to_string(spec.access));
  outcome.kv.fp16_conv = std::string(to_string(spec.fp16_conv));
  outcome.has_cpu_pin = true;
  outcome.cpu_pin.policy = std::string(to_string(spec.pin));
  outcome.cpu_pin.source = pin_plan.source;
  outcome.cpu_pin.requested = pin_plan.cpus;
  outcome.cpu_pin.observed.assign(static_cast<std::size_t>(workers), -1);
  outcome.kv.tokens = g.tokens;
  outcome.kv.layers = g.layers;
  outcome.kv.kv_heads = g.kv_heads;
  outcome.kv.head_dim = g.head_dim;
  outcome.kv.block_tokens = g.block_tokens;
  outcome.kv.blocks = g.blocks();
  outcome.kv.blocks_per_layer = g.blocks_per_layer();
  outcome.kv.elements = g.elements();
  outcome.kv.elements_per_block = g.elements_per_block();
  outcome.kv.block_bytes = g.block_bytes();
  outcome.kv.pool_bytes = g.pool_bytes();
  outcome.kv.metadata_bytes = g.metadata_bytes();
  outcome.kv.selected_blocks = spec.selected();
  outcome.kv.selection_ratio = spec.selection_ratio;
  outcome.kv.stride_blocks = spec.stride_blocks;
  outcome.kv.traffic_definition = traffic_definition(spec.op);
  outcome.kv.validation_enabled = spec.validate;
  outcome.kv.reference_ms = reference_ms;
  outcome.kv.selection_prep_ms = selection_ms;
  outcome.memory_required_bytes = required;
  outcome.memory_budget_bytes = spec.max_size_bytes;
  outcome.memory_available_bytes = hw.memory.available_bytes;
  outcome.elements = g.elements();
  const Traffic traffic = expected_traffic(spec);
  outcome.kv.useful_bytes = traffic.useful_bytes;
  outcome.kv.total_traffic_bytes = traffic.total_bytes;
  outcome.gpu = probe_gpu(cfg);
  outcome.probes.emplace_back("cpu", BackendStatus{true, "kv module (host memory)"});

  outcome.notes.emplace_back("layout: pool[layer][block][token_in_block][kv_head][head_dim], "
                             "row-major, little-endian");
  outcome.notes.emplace_back(
      std::string("storage: ") + std::string(to_string(g.dtype)) +
      (g.dtype == DType::Fp16 ? " (IEEE binary16 storage, FP32 arithmetic via software conversion)"
                              : " (native float32)"));
  outcome.notes.emplace_back(std::string("fp16 decode mode: ") + std::string(to_string(spec.fp16_conv)) +
                             (fp16_f16c_available() ? " (F16C/AVX2 compiled in)"
                                                    : " (no F16C/AVX2 in this build)"));
  outcome.notes.emplace_back("blocks_per_layer = ceil(tokens / block_tokens); the last block of a "
                             "layer is partially filled and its padding is allocated but unused");
  if (needs_selection) {
    outcome.notes.emplace_back(
        "scores and the selected block list are computed during prepare (selection_prep_ms) and "
        "are inputs to the measured operation");
  }
  if (is_serial_op(spec.op)) {
    outcome.notes.emplace_back("top-k is a single global ranking: it is measured on one worker");
  }
  outcome.notes.emplace_back("synthetic content is deterministic per seed; it is not a model of "
                             "real KV distributions (docs/kv_workload_model.md §7)");

  RunRecord prepare;
  prepare.phase = Phase::Prepare;
  prepare.backend = Backend::Cpu;
  prepare.thread_id = -1;
  prepare.metrics = {Measurement{"alloc_ms", alloc_ms, "ms"},
                     Measurement{"init_ms", init_ms, "ms"},
                     Measurement{"selection_prep_ms", selection_ms, "ms"},
                     Measurement{"reference_ms", reference_ms, "ms"},
                     Measurement{"bytes_allocated", static_cast<double>(alloc.total()), "B"}};
  outcome.records.push_back(prepare);

  // ---- measured repetitions (persistent workers + barrier) --------------
  const int total_reps = spec.warmup + spec.repetitions;
  const std::uint64_t items = work_items(spec, ws);
  std::vector<std::vector<SliceResult>> slices(
      static_cast<std::size_t>(total_reps),
      std::vector<SliceResult>(static_cast<std::size_t>(workers)));
  std::vector<double> windows(static_cast<std::size_t>(total_reps), 0.0);

  GpuKvPass gpu_pass;
  const bool on_gpu = (spec.backend == Backend::Vulkan);
  OpOutcome gpu_outcome;  // element/block counts for the emitted rows
  QuantError quant_error;  // measured once after the GPU pass

  if (on_gpu) {
    gpu_pass = run_kv_op_gpu(spec, ws, total_reps, gates, spec.warmup);
    for (int rep = 0; rep < total_reps; ++rep) {
      windows[static_cast<std::size_t>(rep)] = gpu_pass.reps[static_cast<std::size_t>(rep)].e2e_ms;
    }
    outcome.gpu.memory_mode = gpu_pass.memory_mode;
    outcome.gpu.memory_type_flags = gpu_pass.memory_type_flags;
    outcome.gpu.heap_index = gpu_pass.heap_index;
    outcome.gpu.timestamp_supported = gpu_pass.timestamp_supported;
    outcome.gpu.timestamp_period_ns = gpu_pass.timestamp_period_ns;
    outcome.gpu.timestamp_valid_bits = gpu_pass.timestamp_valid_bits;
    quant_error = measure_quant_error(spec, ws);
    gpu_outcome.elements_visited = traffic.elements;
    gpu_outcome.blocks_visited = traffic.blocks;
    gpu_outcome.selected = static_cast<std::uint64_t>(spec.selected());
  } else {
    const std::uint64_t per = workers > 0
                                  ? (items + static_cast<std::uint64_t>(workers) - 1) /
                                        static_cast<std::uint64_t>(workers)
                                  : items;
    // The shared harness guarantees that a throwing worker still participates in every
    // barrier; without that, a failed slice would hang the whole experiment.
    const std::vector<int>* pin_cpus = pin_plan.cpus.empty() ? nullptr : &pin_plan.cpus;
    // Gates are optional; run_repetitions must not be handed an empty callable.
    std::function<void()> gate_warmup = gates != nullptr ? gates->warmup : std::function<void()>{};
    std::function<void()> gate_measured =
        gates != nullptr ? gates->measured : std::function<void()>{};
    const auto timings = parallel::run_repetitions(
        workers, total_reps, spec.warmup, gate_warmup ? &gate_warmup : nullptr,
        gate_measured ? &gate_measured : nullptr,
        [&](int w, int rep) -> std::uint64_t {
          const std::uint64_t begin = std::min(items, per * static_cast<std::uint64_t>(w));
          const std::uint64_t finish = std::min(items, begin + per);
          slices[static_cast<std::size_t>(rep)][static_cast<std::size_t>(w)] =
              run_op_slice(spec, ws, begin, finish, false);
          return 0;
        },
        pin_cpus, &observed_cpus);
    for (int rep = 0; rep < total_reps; ++rep) {
      windows[static_cast<std::size_t>(rep)] = timings[static_cast<std::size_t>(rep)].window_seconds;
    }
  }

  // ---- emit rows ---------------------------------------------------------
  OpOutcome last_measured;
  for (int rep = 0; rep < total_reps; ++rep) {
    OpOutcome merged;
    double error_sum = 0.0;
    double scale_sum = 0.0;
    std::uint64_t quant_blocks = 0;
    for (const auto& slice : slices[static_cast<std::size_t>(rep)]) {
      merged.checksum ^= slice.checksum;
      merged.blocks_visited += slice.blocks;
      merged.elements_visited += slice.elements;
      merged.selected += slice.selected;
      merged.ties_resolved += slice.ties;
      error_sum += slice.quant_error_sum;
      scale_sum += slice.quant_scale_sum;
      merged.quant.max_abs_error = std::max(merged.quant.max_abs_error, slice.quant_max_error);
      merged.quant.elements += slice.quant_elements;
      quant_blocks += slice.quant_blocks;
    }
    if (merged.quant.elements > 0) {
      merged.quant.mean_abs_error = error_sum / static_cast<double>(merged.quant.elements);
    }
    if (quant_blocks > 0) {
      merged.quant.scale =
          static_cast<float>(scale_sum / static_cast<double>(quant_blocks));
    }
    if (spec.op == Op::TopKSelection) merged.selected = ws.selected.size();

    const bool warm = rep < spec.warmup;
    RunRecord row;
    row.run_index = warm ? rep : rep - spec.warmup;
    row.thread_id = -1;
    row.phase = warm ? Phase::Warmup : Phase::Measured;
    row.backend = on_gpu ? Backend::Vulkan : Backend::Cpu;
    row.metrics = on_gpu ? gpu_metrics(spec, traffic,
                                       gpu_pass.reps[static_cast<std::size_t>(rep)], quant_error)
                         : measured_metrics(spec, traffic,
                                            windows[static_cast<std::size_t>(rep)], merged);
    outcome.records.push_back(row);
    if (!warm) last_measured = merged;
  }

  // ---- finalize: compare with the reference ------------------------------
  const ScopedTimer verify_timer;
  std::string mismatch;
  if (spec.validate) {
    // Read-only operations are verified on every measured repetition (a checksum
    // that drifts between repetitions is itself a finding); here the last measured
    // repetition is compared buffer-by-buffer as well.
    mismatch = on_gpu ? verify_gpu_against_reference(spec, ws, gpu_pass.checksum, reference)
                      : compare_outcomes(spec, last_measured, reference, ws);
  }
  const double verify_ms = verify_timer.elapsed_s() * 1e3;
  outcome.kv.reference_result = spec.validate ? (mismatch.empty() ? "match" : mismatch) : "disabled";
  outcome.kv.verify_ms = verify_ms;

  RunRecord finalize;
  finalize.phase = Phase::Finalize;
  finalize.backend = Backend::Cpu;
  finalize.thread_id = -1;
  finalize.metrics = {Measurement{"verify_ms", verify_ms, "ms"},
                      Measurement{"verify_ok", mismatch.empty() ? 1.0 : 0.0, "bool"},
                      Measurement{"reference_blocks", static_cast<double>(reference.blocks_visited),
                                  "count"}};
  outcome.records.push_back(finalize);

  outcome.cpu_pin.observed = observed_cpus;
  const ThermalSample thermal = sample_thermal();
  outcome.notes.push_back("thermal at end: " +
                          (thermal.has_cpu_temp
                               ? std::to_string(thermal.cpu_temp_c) + " C CPU, " +
                                     std::to_string(thermal.gpu_temp_c) + " C GPU"
                               : std::string("unavailable")));

  outcome.finished_utc = now_utc_iso8601();
  outcome.wall_seconds = wall.elapsed_s();

  // Write only after the verdict: metadata.json is the "this run completed" marker, so a
  // run that failed verification must leave no marker at all (documented in
  // docs/result_schema.md §5.3, and now true for the KV driver as well).
  if (!mismatch.empty()) {
    throw Error(ErrorCode::Verification,
                "kv reference comparison failed for " + std::string(cli_name(spec.op)) + ": " +
                    mismatch + "(no artefacts written)");
  }

  if (summary != nullptr) {
    std::vector<double> useful_values;
    std::vector<double> total_values;
    std::vector<double> ms_values;
    for (const auto& row : outcome.records) {
      if (row.phase != Phase::Measured) continue;
      for (const auto& m : row.metrics) {
        if (m.metric == "effective_bandwidth_gbps") useful_values.push_back(m.value);
        if (m.metric == "total_traffic_gbps") total_values.push_back(m.value);
        if (m.metric == "elapsed_ms") ms_values.push_back(m.value);
      }
    }
    const Summary useful = summarize(useful_values);
    const Summary total = summarize(total_values);
    const Summary ms = summarize(ms_values);
    std::vector<double> sorted_ms = ms_values;
    std::sort(sorted_ms.begin(), sorted_ms.end());
    summary->experiment_id = experiment_id;
    summary->op = std::string(kv::to_string(spec.op));
    summary->backend = "cpu";
    summary->pin = std::string(to_string(spec.pin));
    summary->fp16_conv = std::string(to_string(spec.fp16_conv));
    summary->tokens = g.tokens;
    summary->pool_bytes = g.pool_bytes();
    summary->k_blocks = spec.selected();
    summary->selectivity = spec.selectivity > 0.0
                               ? spec.selectivity
                               : static_cast<double>(spec.selected()) /
                                     static_cast<double>(std::max<std::uint64_t>(1, g.blocks()));
    summary->threads = workers;
    summary->median_ms = ms.median;
    summary->iqr_ms = sorted_ms.empty() ? 0.0
                                        : percentile_sorted(sorted_ms, 0.75) -
                                              percentile_sorted(sorted_ms, 0.25);
    summary->cv = ms.cv;
    summary->useful_gbps = useful.median;
    summary->total_gbps = total.median;
  }

  // Console summary.
  std::map<std::string, Summary> stats;
  std::map<std::string, std::string> units;
  std::map<std::string, std::vector<double>> values;
  for (const auto& row : outcome.records) {
    if (row.phase != Phase::Measured) continue;
    for (const auto& m : row.metrics) {
      values[m.metric].push_back(m.value);
      units[m.metric] = m.unit;
    }
  }
  std::printf("experiment : %s\n", experiment_id.c_str());
  std::printf("fp16 mode  : %s   pin: %s (%zu cpus)\n",
              std::string(to_string(spec.fp16_conv)).c_str(),
              std::string(to_string(spec.pin)).c_str(), pin_plan.cpus.size());
  std::printf("operation  : %s (%s), %s, %s access\n", std::string(to_string(spec.op)).c_str(),
              std::string(cli_name(spec.op)).c_str(), std::string(to_string(g.dtype)).c_str(),
              std::string(to_string(spec.access)).c_str());
  std::printf("geometry   : %llu tokens x %u layers x %u kv_heads x %u head_dim, block %u tokens\n",
              static_cast<unsigned long long>(g.tokens), g.layers, g.kv_heads, g.head_dim,
              g.block_tokens);
  std::printf("pool       : %s in %llu blocks (%s each), metadata %s\n",
              human_bytes(g.pool_bytes()).c_str(), static_cast<unsigned long long>(g.blocks()),
              human_bytes(g.block_bytes()).c_str(), human_bytes(g.metadata_bytes()).c_str());
  std::printf("selection  : %llu of %llu blocks; workers %d; %d warm-up + %d measured\n",
              static_cast<unsigned long long>(spec.selected()),
              static_cast<unsigned long long>(g.blocks()), workers, spec.warmup, spec.repetitions);
  std::printf("traffic    : useful %s, total %s\n", human_bytes(traffic.useful_bytes).c_str(),
              human_bytes(traffic.total_bytes).c_str());
  if (spec.validate) {
    std::printf("validation : %s (single-threaded reference took %.1f ms)\n",
                mismatch.empty() ? "match" : "MISMATCH", reference_ms);
  } else {
    std::printf("validation : disabled (--no-validate); results are unverified\n");
  }
  std::printf("\n%-28s %-6s %4s %13s %13s %13s %13s\n", "metric", "unit", "n", "median", "mean",
              "stdev", "max");
  for (auto& [metric, vals] : values) {
    const Summary s = summarize(std::move(vals));
    std::printf("%-28s %-6s %4zu %13.6g %13.6g %13.6g %13.6g\n", metric.c_str(),
                units[metric].c_str(), s.n, s.median, s.mean, s.stdev, s.max);
  }
  std::printf("\ntraffic def: %s\n", traffic_definition(spec.op).c_str());
  return PassOutput{std::move(outcome), std::move(cfg), std::move(hw)};
}

}  // namespace

int run_kv_experiment(Spec spec, const std::string& out_dir, bool force, KvRunSummary* summary) {
  // Resolve and validate first: the experiment id (and therefore the output directory)
  // depends on the resolved decode mode and selection.
  spec.fp16_conv = resolve_fp16_conv(spec.fp16_conv);
  validate(spec);
  const fs::path dir = prepare_output_dir(out_dir, experiment_id_for(spec), force);
  PassOutput pass = execute_pass(std::move(spec), nullptr, summary);
  pass.cfg.out_dir = out_dir;
  pass.cfg.force = force;
  write_results(dir.string(), pass.cfg, pass.hw, pass.outcome);
  std::printf("wrote: %s/{metadata.json,raw.csv,summary.csv}\n", dir.string().c_str());
  return 0;
}

int run_kv_pass(Spec spec, const PassGates* gates, RunOutcome& outcome, Config& cfg) {
  PassOutput pass = execute_pass(std::move(spec), gates, nullptr);
  outcome = std::move(pass.outcome);
  cfg = std::move(pass.cfg);
  return 0;
}

}  // namespace umb::kv
