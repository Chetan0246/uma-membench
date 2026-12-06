#pragma once

#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "umembench/backend.h"
#include "umembench/config.h"
#include "umembench/hardware.h"
#include "umembench/stats.h"
#include "umembench/thermal.h"
#include "umembench/types.h"

namespace umb {

/// Minimal streaming JSON writer. Write-only on purpose: reading JSON back is the
/// job of the Python analysis layer, so the C++ side needs no parser dependency.
/// Caller is responsible for balancing begin/end calls.
class JsonWriter {
 public:
  explicit JsonWriter(std::ostream& out, int indent = 2);

  void begin_object(std::string_view key = {});
  void end_object();
  void begin_array(std::string_view key = {});
  void end_array();

  void field_str(std::string_view key, std::string_view value);
  void field_int(std::string_view key, long long value);
  void field_uint(std::string_view key, unsigned long long value);
  void field_num(std::string_view key, double value);
  void field_bool(std::string_view key, bool value);
  void field_null(std::string_view key);

  // Array elements (no key).
  void element_str(std::string_view value);
  void element_uint(unsigned long long value);

 private:
  void open(std::string_view key, char bracket);
  void close(char bracket);
  void prefix(std::string_view key);
  void indent_newline();
  static std::string quote(std::string_view s);

  std::ostream& out_;
  int indent_ = 2;
  int depth_ = 0;
  std::vector<bool> first_in_container_;  // true => container is still empty
};

/// Everything a concurrent (or baseline-of-a-concurrent-set) run records about the
/// experiment's concurrency design. Serialized as `metadata.contention`.
struct ContentionInfo {
  std::string mode;      // cpu_only | gpu_only | concurrent
  std::string scenario;  // free-form label from the plan, e.g. "seq-cpu__random-gpu"
  int set_index = 0;     // which repetition of the whole condition set
  int order_index = 0;   // position in the randomised execution order
  int streams = 1;
  std::string sync_mechanism;
  /// How long the earlier-arriving stream waited before warm-up (backend setup
  /// imbalance). Recorded because it is a harness property, not interference.
  double sync_warmup_wait_us = -1.0;
  /// Spread of arrivals at the measured gate: how simultaneously the measured
  /// windows started. -1 when no gate was used.
  double sync_measured_skew_us = -1.0;

  std::string cpu_workload, gpu_workload;
  int cpu_threads = 0;
  std::uint64_t cpu_working_set_bytes = 0, cpu_stride_bytes = 0;
  std::uint64_t gpu_working_set_bytes = 0, gpu_stride_bytes = 0;

  // The baseline/sibling experiment ids this condition is compared against.
  std::string cpu_baseline_id, gpu_baseline_id;

  // KV primary stream (M6). Empty `kv_op` means the primary stream is a plain memory
  // workload, i.e. the M2 behaviour; nothing here is filled in when no KV op ran.
  std::string primary_stream;    // "cpu" | "gpu" | "cpu-kv:scan" | "gpu-kv:gather"
  std::string secondary_stream;  // "gpu" | "cpu"
  std::string kv_op;
  std::string kv_backend;  // "cpu" | "vulkan"
  std::string kv_profile;
  std::uint64_t kv_tokens = 0, kv_pool_bytes = 0, kv_selected_blocks = 0;
  double kv_selectivity = 0.0;
  std::string kv_reference_result;  // "match" | "disabled" | mismatch description

  int cooldown_ms = 0;
  int sets = 1;
  bool randomize_order = false;
  std::uint64_t order_seed = 0;

  // Clock statistics collected *during* the measured window (see ClockSampler).
  // These are what separate "lower clock" from "less memory".
  int clock_samples = 0;
  double cpu_freq_measured_mean_mhz = 0.0;
  double cpu_freq_measured_min_mhz = 0.0;
  double cpu_freq_measured_max_mhz = 0.0;
  bool has_gpu_clock_samples = false;
  double gpu_sclk_measured_mean_mhz = 0.0;
  double gpu_sclk_measured_min_mhz = 0.0;
  double gpu_sclk_measured_max_mhz = 0.0;

  ThermalSample thermal_before;        // just before the run (includes setup)
  ThermalSample thermal_measured_start;  // the instant the measured window opened
  ThermalSample thermal_after;
  /// RAPL package energy over the whole condition, including setup and verification.
  /// Not a per-repetition energy and not idle-corrected; -1 when unavailable.
  double run_energy_joules = -1.0;
};

/// Everything a KV-shaped run records about its tensor geometry and traffic
/// accounting. Serialized as `metadata.kv`.
struct KvInfo {
  std::string op, dtype, access;
  std::string fp16_conv;  // "f16c" | "scalar" (resolved, never "auto")
  std::uint64_t tokens = 0, layers = 0, kv_heads = 0, head_dim = 0, block_tokens = 0;
  std::uint64_t blocks = 0, blocks_per_layer = 0, elements = 0, elements_per_block = 0;
  std::uint64_t block_bytes = 0, pool_bytes = 0, metadata_bytes = 0;
  std::uint64_t selected_blocks = 0;
  double selection_ratio = 0.0;
  std::uint32_t stride_blocks = 1;
  std::uint64_t useful_bytes = 0, total_traffic_bytes = 0;
  std::string traffic_definition;
  bool validation_enabled = false;
  std::string reference_result;  // "match" | mismatch description | "disabled"
  double reference_ms = -1.0;
  double selection_prep_ms = 0.0;
  double verify_ms = -1.0;
};

/// The complete record of one experiment, independent of how it was produced.
struct RunOutcome {
  std::string experiment_id;
  std::string started_utc;
  std::string finished_utc;
  double wall_seconds = 0.0;
  Backend backend_requested = Backend::Auto;
  Backend backend_used = Backend::Cpu;
  std::string backend_detail;
  int threads = 1;
  std::string threads_note;
  GpuProbe gpu;
  std::vector<std::pair<std::string, BackendStatus>> probes;
  std::vector<RunRecord> records;
  std::vector<std::string> notes;

  // Workload accounting, resolved by the runner + backend before serialization.
  std::uint64_t elements = 0;             // strided slots in the working set
  std::uint64_t inner_passes = 1;         // passes over the working set per repetition
  int accumulators = 1;                   // independent read accumulators used by the kernel
  std::uint64_t bytes_per_pass = 0;       // counted bytes for one pass (see transfer_definition)
  std::uint64_t memory_required_bytes = 0;
  std::uint64_t memory_budget_bytes = 0;
  std::uint64_t memory_available_bytes = 0;

  bool has_contention = false;
  ContentionInfo contention;

  bool has_kv = false;
  KvInfo kv;

  /// Thermal/clock state around the measured window. Recorded for every run: without
  /// it a reader cannot tell whether two bandwidth numbers were taken at the same
  /// frequency, which is the single largest confounder on an unpinned machine.
  /// Worker affinity, recorded so a reader knows whether threads could migrate.
  bool has_cpu_pin = false;
  PinReport cpu_pin;

  bool has_thermal = false;
  ThermalSample thermal_before;
  ThermalSample thermal_after;
  double run_energy_joules = -1.0;  // RAPL package delta over the whole run, -1 if unreadable
};

/// One line of `sweep-summary.csv`: a whole experiment collapsed to one metric.
struct SweepRow {
  std::string experiment_id;
  std::string workload;
  std::string metric;
  std::string unit;
  std::uint64_t working_set_bytes = 0;
  std::uint64_t stride_bytes = 0;
  int threads = 0;
  Summary summary;
};

/// Writes metadata.json (JSON), raw.csv and summary.csv into `dir`.
/// Ordering contract: raw.csv and summary.csv first, metadata.json last — its
/// presence marks a complete experiment. Each file is written to "<name>.tmp"
/// and renamed, so a crash never leaves a half-written artefact under the final name.
void write_results(const std::string& dir, const Config& cfg, const HardwareSnapshot& hw,
                   const RunOutcome& outcome);

/// Writes `sweep-summary.csv` (one row per experiment/metric) next to the
/// experiment directories, so a whole sweep is loadable with one call.
void write_sweep_summary(const std::string& path, const std::vector<SweepRow>& rows);

/// Distinct (metric, unit) pairs present in the outcome, in first-seen order.
std::vector<std::pair<std::string, std::string>> metrics_of(const RunOutcome& outcome);

}  // namespace umb
