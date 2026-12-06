// Concurrent CPU + integrated-GPU memory experiments.
//
// Design (see docs/contention_methodology.md):
//   * The baselines are the *same* run path as a single experiment; the only
//     difference in the concurrent condition is that both backends call a shared
//     gate before their first measured repetition. Workload definitions are
//     therefore identical by construction, not by convention.
//   * Every row carries its backend, so one raw.csv holds both streams.
//   * Order is randomised per set with a recorded seed; the whole set can be
//     repeated, which is what makes run-to-run variability measurable.
//   * Thermal/clock state is sampled around every condition (never assumed), and a
//     cooldown is recorded alongside it rather than used as a thermal argument.
//   * Ratios are reported as associations between co-execution and throughput or
//     latency. No PMU counters are available here, so no DRAM-controller claim is
//     made — the report says so explicitly.

#include "umembench/contention.h"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "internal_util.h"
#include "umembench/backend.h"
#include "umembench/error.h"
#include "umembench/hardware.h"
#include "umembench/kv.h"
#include "umembench/serialize.h"
#include "umembench/stats.h"
#include "umembench/thermal.h"
#include "umembench/timing.h"
#include "umembench/types.h"
#include "umembench/version.h"

namespace fs = std::filesystem;

namespace umb {
namespace {

using Clock = std::chrono::steady_clock;

/// Phase ordering used when merging the two streams into one deterministic raw.csv.
int phase_rank(Phase p) {
  switch (p) {
    case Phase::Prepare: return 0;
    case Phase::Warmup: return 1;
    case Phase::Measured: return 2;
    case Phase::Finalize: return 3;
  }
  return 4;
}

/// Per-stream median/statistics of the measured aggregate rows.
struct StreamSummaries {
  std::map<std::string, Summary> by_metric;  // metric -> summary
  std::map<std::string, std::string> unit_of;  // metric -> unit (from the rows)
};

StreamSummaries summarize_measured(const RunOutcome& outcome, Backend want) {
  std::map<std::string, std::vector<double>> values;
  for (const auto& rec : outcome.records) {
    if (rec.phase != Phase::Measured || rec.thread_id != -1) continue;
    if (rec.backend != want) continue;
    for (const auto& m : rec.metrics) values[m.metric].push_back(m.value);
  }
  StreamSummaries out;
  for (auto& [metric, v] : values) out.by_metric[metric] = summarize(std::move(v));
  for (const auto& rec : outcome.records) {
    if (rec.phase != Phase::Measured || rec.thread_id != -1 || rec.backend != want) continue;
    for (const auto& m : rec.metrics) out.unit_of[m.metric] = m.unit;
  }
  return out;
}

void sleep_ms(int ms) {
  if (ms <= 0) return;
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

}  // namespace

// ---------------------------------------------------------------------------
// StartGate
// ---------------------------------------------------------------------------
StartGate::StartGate(int streams) : total_(std::max(1, streams)) {}

void StartGate::arrive_and_wait() {
  std::unique_lock<std::mutex> lock(mutex_);
  ++arrived_;
  if (arrived_ == 1) first_arrival_ = Clock::now();
  if (arrived_ >= total_) {
    if (!open_) {
      open_ = true;
      const auto release = Clock::now();
      skew_us_ = std::chrono::duration<double, std::micro>(release - first_arrival_).count();
    }
    cv_.notify_all();
    return;
  }
  // A partner that never arrives would hang the whole experiment; fail loudly
  // instead (a stream that threw before reaching the gate calls abort()).
  if (!cv_.wait_for(lock, std::chrono::seconds(120), [this] { return open_; })) {
    throw Error(ErrorCode::Runtime,
                "start gate timed out after 120 s waiting for the partner stream; the other "
                "backend probably failed before reaching the gate");
  }
}

void StartGate::abort() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    open_ = true;
    aborted_ = true;
  }
  cv_.notify_all();
}

double StartGate::skew_us() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return skew_us_;
}

int StartGate::arrivals() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return arrived_;
}

bool StartGate::aborted() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return aborted_;
}

// ---------------------------------------------------------------------------
// ratios
// ---------------------------------------------------------------------------
ContentionRatios compute_ratios(double cpu_baseline, double cpu_concurrent, double gpu_baseline,
                                double gpu_concurrent, bool cpu_metric_is_latency) {
  ContentionRatios r;
  r.cpu_baseline = cpu_baseline;
  r.cpu_concurrent = cpu_concurrent;
  r.gpu_baseline = gpu_baseline;
  r.gpu_concurrent = gpu_concurrent;
  r.cpu_metric_is_latency = cpu_metric_is_latency;

  const bool cpu_ok = cpu_baseline > 0.0 && cpu_concurrent > 0.0;
  const bool gpu_ok = gpu_baseline > 0.0 && gpu_concurrent > 0.0;
  if (!cpu_ok && !gpu_ok) return r;

  if (cpu_ok) {
    r.cpu_slowdown = cpu_metric_is_latency ? (cpu_concurrent / cpu_baseline)
                                           : (cpu_baseline / cpu_concurrent);
  }
  if (gpu_ok) r.gpu_slowdown = gpu_baseline / gpu_concurrent;

  // Combined / interference only make sense when both sides are throughputs.
  if (!cpu_metric_is_latency && cpu_ok && gpu_ok) {
    r.combined_effective = cpu_concurrent + gpu_concurrent;
    const double baseline_sum = cpu_baseline + gpu_baseline;
    if (baseline_sum > 0.0) r.interference_ratio = r.combined_effective / baseline_sum;
  }
  r.defined = true;
  return r;
}

std::vector<std::string> contention_order(const std::vector<std::string>& modes, bool randomize,
                                          std::uint64_t seed, int set_index) {
  std::vector<std::string> order = modes;
  if (randomize) {
    std::mt19937_64 rng(seed + static_cast<std::uint64_t>(set_index));
    std::shuffle(order.begin(), order.end(), rng);
  }
  return order;
}

ClockDecomposition decompose_slowdown(double observed_slowdown, double baseline_clock_mhz,
                                      double concurrent_clock_mhz) {
  ClockDecomposition out;
  if (!(baseline_clock_mhz > 0.0) || !(concurrent_clock_mhz > 0.0)) return out;
  out.clock_ratio = concurrent_clock_mhz / baseline_clock_mhz;
  out.expected_slowdown = 1.0 / out.clock_ratio;
  if (observed_slowdown > 0.0 && out.expected_slowdown > 0.0) {
    out.unexplained_slowdown = observed_slowdown / out.expected_slowdown;
  }
  return out;
}

Error kv_stream_failure(const std::string& detail, ErrorCode code) {
  return Error(code, "kv primary stream failed: " + detail);
}

const char* primary_metric(Workload workload, Backend backend) {
  if (backend == Backend::Vulkan) return "useful_word_bandwidth_gbps";
  return (workload == Workload::PointerChase) ? "latency_ns_per_access"
                                              : "effective_bandwidth_gbps";
}

// ---------------------------------------------------------------------------
// plan helpers
// ---------------------------------------------------------------------------
namespace {

std::string scenario_label(const ContentionPlan& plan) {
  if (!plan.scenario.empty()) return internal::sanitize(plan.scenario);
  std::ostringstream os;
  if (plan.kv.enabled) {
    // Say which operation ran and where, so an id never looks like a plain memory run.
    os << "kv-" << kv::cli_name(plan.kv.spec.op) << '-'
       << (plan.kv.spec.backend == Backend::Cpu ? "cpu" : "gpu") << "-primary__"
       << cli_name(plan.kv.spec.backend == Backend::Cpu ? plan.gpu.workload
                                                        : plan.cpu.workload)
       << "-aggressor";
  } else {
    os << cli_name(plan.cpu.workload) << "-cpu__" << cli_name(plan.gpu.workload) << "-gpu";
  }
  return internal::sanitize(os.str());
}

ContentionInfo base_info(const ContentionPlan& plan, const std::string& scenario,
                         const std::string& mode, int set_index, int order_index,
                         int streams) {
  ContentionInfo c;
  c.mode = mode;
  c.scenario = scenario;
  c.set_index = set_index;
  c.order_index = order_index;
  c.streams = streams;
  c.sync_mechanism =
      (streams > 1)
          ? "two shared StartGates: one before warm-up (aligns the heating/setup phase so the "
            "faster-starting stream does not idle before measuring) and one before the first "
            "measured repetition (aligns the measured windows); each backend releases its own "
            "workers from a single point and keeps per-repetition alignment with std::barrier"
          : "none (single stream, no gate)";
  c.cpu_workload = std::string(cli_name(plan.cpu.workload));
  c.gpu_workload = std::string(cli_name(plan.gpu.workload));
  c.cpu_threads = plan.cpu.threads;
  c.cpu_working_set_bytes = plan.cpu.working_set_bytes;
  c.cpu_stride_bytes = plan.cpu.stride_bytes;
  c.gpu_working_set_bytes = plan.gpu.working_set_bytes;
  c.gpu_stride_bytes = plan.gpu.stride_bytes;
  c.cooldown_ms = plan.cooldown_ms;
  c.sets = plan.sets;
  c.randomize_order = plan.randomize_order;
  c.order_seed = plan.order_seed;
  return c;
}

struct ConditionResult {
  std::string mode;
  std::string experiment_id;
  int set_index = 0;
  int order_index = 0;
  RunOutcome outcome;
  StreamSummaries cpu_stats;
  StreamSummaries gpu_stats;
  ThermalSample thermal_before;
  ThermalSample thermal_measured_start;
  ThermalSample thermal_after;
  double run_energy_joules = -1.0;
  double wall_seconds = 0.0;
  double sync_warmup_wait_us = -1.0;
  double sync_measured_skew_us = -1.0;
  ClockSampler::Stats clocks;
};

/// Copies everything a condition records about its window out of the outcome's
/// contention block. One place, so no condition can record a different field set.
void fill_condition_from_outcome(ConditionResult& r) {
  const ContentionInfo& c = r.outcome.contention;
  r.thermal_before = c.thermal_before;
  r.thermal_measured_start = c.thermal_measured_start;
  r.thermal_after = c.thermal_after;
  r.run_energy_joules = c.run_energy_joules;
  r.wall_seconds = r.outcome.wall_seconds;
  r.sync_warmup_wait_us = c.sync_warmup_wait_us;
  r.sync_measured_skew_us = c.sync_measured_skew_us;
  r.clocks.samples = c.clock_samples;
  r.clocks.cpu_freq_mean_mhz = c.cpu_freq_measured_mean_mhz;
  r.clocks.cpu_freq_min_mhz = c.cpu_freq_measured_min_mhz;
  r.clocks.cpu_freq_max_mhz = c.cpu_freq_measured_max_mhz;
  r.clocks.has_gpu = c.has_gpu_clock_samples;
  r.clocks.gpu_sclk_mean_mhz = c.gpu_sclk_measured_mean_mhz;
  r.clocks.gpu_sclk_min_mhz = c.gpu_sclk_measured_min_mhz;
  r.clocks.gpu_sclk_max_mhz = c.gpu_sclk_measured_max_mhz;
}

/// Samples the thermal/clock state at the instant a measured window opens and across
/// it. Shared by every condition (baseline, CPU+GPU concurrent, KV primary) so the
/// clock decomposition is comparable across them.
class WindowSampler {
 public:
  void mark_measured_start() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (sampled_) return;
    start_sample_ = sample_thermal();
    clocks_.start();  // samples until finish(), i.e. across the measured window
    sampled_ = true;
  }

  bool sampled() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return sampled_;
  }

  ThermalSample start_sample() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return start_sample_;
  }

  ClockSampler::Stats finish() { return clocks_.stop(); }

 private:
  mutable std::mutex mutex_;
  ThermalSample start_sample_;
  ClockSampler clocks_;
  bool sampled_ = false;
};

/// Records what the sampler saw into a contention block (sampled data only).
void apply_window(ContentionInfo& info, const ThermalSample& start,
                  const ClockSampler::Stats& clocks) {
  info.thermal_measured_start = start;
  info.clock_samples = clocks.samples;
  info.cpu_freq_measured_mean_mhz = clocks.cpu_freq_mean_mhz;
  info.cpu_freq_measured_min_mhz = clocks.cpu_freq_min_mhz;
  info.cpu_freq_measured_max_mhz = clocks.cpu_freq_max_mhz;
  info.has_gpu_clock_samples = clocks.has_gpu;
  info.gpu_sclk_measured_mean_mhz = clocks.gpu_sclk_mean_mhz;
  info.gpu_sclk_measured_min_mhz = clocks.gpu_sclk_min_mhz;
  info.gpu_sclk_measured_max_mhz = clocks.gpu_sclk_max_mhz;
}

/// Which metric represents a stream in the ratio computation.
struct StreamMetric {
  Backend backend = Backend::Cpu;
  std::string metric;
  bool is_latency = false;
};

/// Which two streams a contention report compares, how they are labelled, and (in KV
/// mode) which operation the primary stream ran.
struct ReportShape {
  StreamMetric primary;
  StreamMetric secondary;
  std::string primary_label;    // "cpu" | "cpu-kv:scan" | "gpu-kv:gather"
  std::string secondary_label;  // "gpu" | "cpu"
  std::string kv_op;            // empty for the generic CPU-vs-GPU mode
};

const StreamMetric& metric_for_backend(const ReportShape& shape, Backend backend) {
  return (shape.primary.backend == backend) ? shape.primary : shape.secondary;
}



/// Runs CPU and GPU at the same time and merges both streams into one experiment.
RunOutcome run_concurrent_once(const Config& cpu_cfg, const Config& gpu_cfg,
                               const HardwareSnapshot& hw, const ContentionInfo& info,
                               const std::string& experiment_id, double* measured_skew_us) {
  RunOutcome outcome;
  outcome.backend_requested = Backend::Cpu;
  outcome.backend_used = Backend::Cpu;  // primary label; each row carries its own backend
  outcome.experiment_id = experiment_id;
  outcome.started_utc = now_utc_iso8601();
  outcome.has_contention = true;
  outcome.contention = info;
  outcome.threads = cpu_cfg.effective_threads(
      internal::stoi_or(hw.allowed_cpus, hw.cpu.logical_cpus));
  outcome.elements = element_count(cpu_cfg.working_set_bytes, cpu_cfg.stride_bytes);
  outcome.bytes_per_pass =
      counted_bytes_per_pass(cpu_cfg.workload, cpu_cfg.working_set_bytes, cpu_cfg.stride_bytes);
  outcome.accumulators = cpu_cfg.accumulators;
  outcome.memory_required_bytes = required_memory_bytes(cpu_cfg) + required_memory_bytes(gpu_cfg);
  outcome.memory_budget_bytes = cpu_cfg.max_size_bytes;
  outcome.memory_available_bytes = hw.memory.available_bytes;
  outcome.gpu = probe_gpu(gpu_cfg);

  auto cpu_backend = make_backend(Backend::Cpu, cpu_cfg);
  auto gpu_backend = make_backend(Backend::Vulkan, gpu_cfg);
  const BackendStatus cpu_status = cpu_backend->status();
  const BackendStatus gpu_status = gpu_backend->status();
  outcome.probes.emplace_back("cpu", cpu_status);
  outcome.probes.emplace_back("vulkan", gpu_status);
  outcome.backend_detail = "concurrent: cpu + vulkan";
  if (!cpu_status.available) {
    throw Error(ErrorCode::BackendUnavailable, "cpu backend unavailable: " + cpu_status.detail);
  }
  if (!gpu_status.available) {
    throw Error(ErrorCode::BackendUnavailable, "gpu backend unavailable: " + gpu_status.detail);
  }

  StartGate warmup_gate(2);
  StartGate measured_gate(2);
  // Sample thermal/clock state at the exact instant the measured window opens: this is
  // what distinguishes "the stream was slower" from "the stream ran at a lower clock".
  WindowSampler sampler;
  std::function<void()> cpu_warmup_gate = [&warmup_gate] { warmup_gate.arrive_and_wait(); };
  std::function<void()> gpu_warmup_gate = [&warmup_gate] { warmup_gate.arrive_and_wait(); };
  std::function<void()> cpu_measured_gate = [&] {
    measured_gate.arrive_and_wait();
    sampler.mark_measured_start();
  };
  std::function<void()> gpu_measured_gate = [&] {
    measured_gate.arrive_and_wait();
    sampler.mark_measured_start();
  };

  std::vector<std::string> cpu_notes;
  std::vector<std::string> gpu_notes;
  std::uint64_t cpu_inner = 1;
  std::uint64_t gpu_inner = 1;

  RunSpec cpu_spec;
  cpu_spec.cfg = &cpu_cfg;
  cpu_spec.hw = &hw;
  cpu_spec.threads = outcome.threads;
  cpu_spec.notes = &cpu_notes;
  cpu_spec.inner_passes = &cpu_inner;
  cpu_spec.gate_warmup = &cpu_warmup_gate;
  cpu_spec.gate_measured = &cpu_measured_gate;
  PinReport cpu_pin_report;
  cpu_spec.pin = &cpu_pin_report;

  RunSpec gpu_spec;
  gpu_spec.cfg = &gpu_cfg;
  gpu_spec.hw = &hw;
  gpu_spec.threads = 1;
  gpu_spec.notes = &gpu_notes;
  gpu_spec.inner_passes = &gpu_inner;
  gpu_spec.gate_warmup = &gpu_warmup_gate;
  gpu_spec.gate_measured = &gpu_measured_gate;

  std::vector<RunRecord> cpu_rows;
  std::vector<RunRecord> gpu_rows;
  std::string cpu_error;
  std::string gpu_error;

  const ScopedTimer wall;
  outcome.contention.thermal_before = sample_thermal();

  std::thread cpu_thread([&] {
    try {
      cpu_backend->run(cpu_spec, [&cpu_rows](const RunRecord& r) { cpu_rows.push_back(r); });
    } catch (const std::exception& e) {
      cpu_error = e.what();
      warmup_gate.abort();
      measured_gate.abort();
    }
  });

  try {
    gpu_backend->run(gpu_spec, [&gpu_rows](const RunRecord& r) { gpu_rows.push_back(r); });
  } catch (const std::exception& e) {
    gpu_error = e.what();
    warmup_gate.abort();
    measured_gate.abort();
  }
  cpu_thread.join();

  outcome.contention.thermal_measured_start = sampler.start_sample();
  outcome.contention.thermal_after = sample_thermal();
  const ClockSampler::Stats clocks = sampler.finish();
  apply_window(outcome.contention, sampler.start_sample(), clocks);
  outcome.contention.run_energy_joules =
      energy_delta_joules(outcome.contention.thermal_before, outcome.contention.thermal_after);
  if (!cpu_pin_report.requested.empty() || cpu_pin_report.policy != "none") {
    outcome.has_cpu_pin = true;
    outcome.cpu_pin = cpu_pin_report;
  }
  outcome.contention.sync_warmup_wait_us = warmup_gate.skew_us();
  outcome.contention.sync_measured_skew_us = measured_gate.skew_us();
  if (measured_skew_us != nullptr) *measured_skew_us = measured_gate.skew_us();
  outcome.wall_seconds = wall.elapsed_s();

  if (!cpu_error.empty()) throw Error(ErrorCode::Runtime, "cpu stream failed: " + cpu_error);
  if (!gpu_error.empty()) throw Error(ErrorCode::Runtime, "gpu stream failed: " + gpu_error);
  if (measured_gate.arrivals() < 2) {
    throw Error(ErrorCode::Runtime,
                "only one stream reached the measured-phase gate; refusing to report a "
                "concurrent result");
  }

  outcome.records.reserve(cpu_rows.size() + gpu_rows.size());
  outcome.records.insert(outcome.records.end(), cpu_rows.begin(), cpu_rows.end());
  outcome.records.insert(outcome.records.end(), gpu_rows.begin(), gpu_rows.end());
  std::stable_sort(outcome.records.begin(), outcome.records.end(),
                   [](const RunRecord& a, const RunRecord& b) {
                     if (phase_rank(a.phase) != phase_rank(b.phase)) {
                       return phase_rank(a.phase) < phase_rank(b.phase);
                     }
                     if (a.backend != b.backend) return a.backend == Backend::Cpu;
                     if (a.run_index != b.run_index) return a.run_index < b.run_index;
                     return a.thread_id < b.thread_id;
                   });

  for (const auto& n : cpu_notes) outcome.notes.push_back("cpu: " + n);
  for (const auto& n : gpu_notes) outcome.notes.push_back("gpu: " + n);
  outcome.notes.emplace_back("concurrent condition: both streams released by a shared gate before "
                             "their first measured repetition");
  outcome.notes.emplace_back("rows are tagged per backend; the aggregate rows (thread_id=-1) are "
                             "the per-stream totals for the same wall-clock window");
  outcome.notes.emplace_back("CPU and GPU metrics count different byte definitions (see "
                             "docs/experiment_methodology.md); the combined value is a sum of "
                             "effective rates, not a DRAM controller measurement");

  outcome.finished_utc = now_utc_iso8601();
  return outcome;
}

/// Creates (or clears, with --force) the directory of one condition.
fs::path ensure_output_dir(const ContentionPlan& plan, const std::string& experiment_id) {
  const fs::path dir = fs::path(plan.out_dir) / experiment_id;
  std::error_code ec;
  if (fs::exists(dir, ec) && !plan.force) {
    throw Error(ErrorCode::Config, "output directory already exists: " + dir.string() +
                                       " (use --force to replace it)");
  }
  if (fs::exists(dir, ec)) fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  if (ec) throw Error(ErrorCode::Config, "cannot create " + dir.string() + ": " + ec.message());
  return dir;
}

/// Runs one single-stream condition (a baseline, with or without a partner present) and
/// records where its measured window opened. The same code path serves the CPU baseline,
/// the GPU baseline and the KV primary-only condition.
ConditionResult run_single_stream_condition(const ContentionPlan& plan, const Config& cfg_in,
                                            const ContentionInfo& info,
                                            const std::string& experiment_id) {
  Config cfg = cfg_in;
  cfg.experiment_id = experiment_id;
  cfg.force = plan.force;
  cfg.out_dir = plan.out_dir;
  // A single-stream gate still samples the state at the start of the measured window, so
  // baselines and the concurrent condition are observed identically.
  StartGate gate(1);
  WindowSampler sampler;
  std::function<void()> hook = [&] {
    gate.arrive_and_wait();
    sampler.mark_measured_start();
  };
  ConditionResult result;
  result.mode = info.mode;
  result.set_index = info.set_index;
  result.order_index = info.order_index;
  result.experiment_id = experiment_id;
  internal::run_one(cfg, &result.outcome, &info, &experiment_id, &hook);
  const ClockSampler::Stats clocks = sampler.finish();
  apply_window(result.outcome.contention, sampler.start_sample(), clocks);
  fill_condition_from_outcome(result);
  internal::print_summary(cfg, result.outcome,
                          (fs::path(plan.out_dir) / experiment_id).string());
  return result;
}

/// Per-backend statistics of a condition. Both maps are filled (empty when a backend did
/// not take part), so a condition's role never changes how it is summarised.
void summarize_condition(ConditionResult& result) {
  result.cpu_stats = summarize_measured(result.outcome, Backend::Cpu);
  result.gpu_stats = summarize_measured(result.outcome, Backend::Vulkan);
}

int write_contention_report(const ContentionPlan& plan, const std::string& scenario,
                            const std::vector<ConditionResult>& results,
                            const std::vector<std::vector<std::string>>& orders,
                            const GpuProbe& probe, const ReportShape& shape,
                            const kv::Spec* kv_spec, const std::string& kv_profile);

int run_kv_contention(const ContentionPlan& plan, const HardwareSnapshot& hw,
                      const GpuProbe& probe);

}  // namespace

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------
int run_contention(const ContentionPlan& plan_in) {
  ContentionPlan plan = plan_in;
  plan.cpu.backend = Backend::Cpu;
  plan.gpu.backend = Backend::Vulkan;
  validate(plan.cpu);
  validate(plan.gpu);

  const std::string scenario = scenario_label(plan);
  const HardwareSnapshot hw = discover_hardware();
  const GpuProbe probe = probe_gpu(plan.gpu);
  const bool gpu_ok = plan.include_gpu && probe.device_found && probe.device_local_host_visible;

  internal::check_memory_policy(plan.cpu, hw, gpu_ok ? required_memory_bytes(plan.gpu) : 0);
  if (!probe.device_found) {
    std::fprintf(stderr,
                 "note: no GPU backend available (%s); running the CPU-only baseline. "
                 "No GPU condition is recorded, because none was measured.\n",
                 probe.reason.c_str());
  } else if (!probe.device_local_host_visible) {
    std::fprintf(stderr,
                 "note: GPU present but without a zero-copy memory type (%s); GPU baseline "
                 "skipped rather than measured with an unverified path.\n",
                 probe.reason.c_str());
  }

  if (plan.kv.enabled) return run_kv_contention(plan, hw, probe);

  std::vector<std::string> modes{"cpu_only"};
  if (gpu_ok) {
    modes.push_back("gpu_only");
    modes.push_back("concurrent");
  }

  std::printf("contention scenario : %s\n", scenario.c_str());
  std::printf("cpu stream          : %s, %s, stride %llu B, threads %d\n",
              std::string(cli_name(plan.cpu.workload)).c_str(),
              human_bytes(plan.cpu.working_set_bytes).c_str(),
              static_cast<unsigned long long>(plan.cpu.stride_bytes), plan.cpu.threads);
  std::printf("gpu stream          : %s, %s, stride %llu B\n",
              std::string(cli_name(plan.gpu.workload)).c_str(),
              human_bytes(plan.gpu.working_set_bytes).c_str(),
              static_cast<unsigned long long>(plan.gpu.stride_bytes));
  std::printf("conditions          : ");
  for (const auto& m : modes) std::printf("%s ", m.c_str());
  std::printf("| sets %d | cooldown %d ms | order %s (seed %llu)\n", plan.sets,
              plan.cooldown_ms, plan.randomize_order ? "randomised" : "fixed",
              static_cast<unsigned long long>(plan.order_seed));
  const ThermalSample thermal_now = sample_thermal();
  if (!describe_thermal(thermal_now).empty()) {
    std::printf("thermal before run  : %s", describe_thermal(thermal_now).c_str());
  }
  std::printf("\n");

  std::vector<ConditionResult> results;
  std::vector<std::vector<std::string>> orders;

  for (int set = 0; set < plan.sets; ++set) {
    const std::vector<std::string> order =
        contention_order(modes, plan.randomize_order, plan.order_seed, set);
    orders.push_back(order);

    for (std::size_t idx = 0; idx < order.size(); ++idx) {
      const std::string& mode = order[idx];
      if (!results.empty()) sleep_ms(plan.cooldown_ms);

      const std::string experiment_id =
          internal::sanitize(scenario + "-" + mode + "-set" + std::to_string(set));
      ContentionInfo info =
          base_info(plan, scenario, mode, set, static_cast<int>(idx), mode == "concurrent" ? 2 : 1);

      // Point each condition at the baselines of the same set (for the report).
      for (const auto& prev : results) {
        if (prev.set_index != set) continue;
        if (prev.mode == "cpu_only") info.cpu_baseline_id = prev.experiment_id;
        if (prev.mode == "gpu_only") info.gpu_baseline_id = prev.experiment_id;
      }
      std::printf("\n--- set %d, order %zu: %s (%s)\n", set, idx, mode.c_str(),
                  experiment_id.c_str());
      ConditionResult result;
      result.mode = mode;
      result.set_index = set;
      result.order_index = static_cast<int>(idx);
      result.experiment_id = experiment_id;

      if (mode == "concurrent") {
        result.outcome = run_concurrent_once(plan.cpu, plan.gpu, hw, info, experiment_id,
                                             &result.sync_measured_skew_us);
        const fs::path dir = ensure_output_dir(plan, experiment_id);
        write_results(dir.string(), plan.cpu, hw, result.outcome);
        internal::print_summary(plan.cpu, result.outcome, dir.string());
        fill_condition_from_outcome(result);
      } else {
        result = run_single_stream_condition(plan,
                                             (mode == "cpu_only") ? plan.cpu : plan.gpu, info,
                                             experiment_id);
      }

      summarize_condition(result);
      results.push_back(std::move(result));
    }
  }

  ReportShape shape;
  shape.primary =
      StreamMetric{Backend::Cpu, primary_metric(plan.cpu.workload, Backend::Cpu),
                   plan.cpu.workload == Workload::PointerChase};
  shape.secondary =
      StreamMetric{Backend::Vulkan, primary_metric(plan.gpu.workload, Backend::Vulkan), false};
  shape.primary_label = "cpu";
  shape.secondary_label = "gpu";
  return write_contention_report(plan, scenario, results, orders, probe, shape, nullptr, "");
}

// ---------------------------------------------------------------------------
// report (shared by the generic and the KV-primary modes)
// ---------------------------------------------------------------------------
namespace {

/// Writes contention-ratios.csv, contention.json and the console report. The shape says
/// which stream is primary and which metric represents it, so the KV-primary mode uses
/// the same reporting path as the M2 CPU-vs-GPU mode.
int write_contention_report(const ContentionPlan& plan, const std::string& scenario,
                            const std::vector<ConditionResult>& results,
                            const std::vector<std::vector<std::string>>& orders,
                            const GpuProbe& probe, const ReportShape& shape,
                            const kv::Spec* kv_spec, const std::string& kv_profile) {
  // ---- derived comparison, per set --------------------------------------
  struct RatioRow {
    int set = 0;
    std::string scenario;
    ContentionRatios ratios;
    double cpu_gpu_baseline_energy = -1.0;
    double combined_energy = -1.0;
    double wall_seconds = 0.0;
    // Clock accounting: separates "ran slower" from "ran at a lower clock".
    double cpu_freq_baseline_mhz = 0.0;
    double cpu_freq_concurrent_mhz = 0.0;
    double gpu_sclk_baseline_mhz = 0.0;
    double gpu_sclk_concurrent_mhz = 0.0;
    double cpu_clock_ratio = 0.0;          // concurrent / baseline
    double cpu_clock_expected_slowdown = 0.0;  // 1 / clock_ratio
    double cpu_unexplained_slowdown = 0.0;     // observed / clock-expected
    int clock_samples = 0;

    // Primary/secondary view: identical numbers to the cpu_*/gpu_* columns above, but
    // keyed by the role the stream played, so a KV operation running on the GPU is not
    // read as "the gpu baseline" by a consumer that assumes a CPU primary.
    double primary_baseline = 0.0, primary_concurrent = 0.0, primary_slowdown = 0.0;
    double secondary_baseline = 0.0, secondary_concurrent = 0.0, secondary_slowdown = 0.0;
    double primary_clock_ratio = 0.0, primary_clock_expected_slowdown = 0.0,
           primary_unexplained_slowdown = 0.0;
  };
  std::vector<RatioRow> ratio_rows;
  const StreamMetric& cpu_metric_spec = metric_for_backend(shape, Backend::Cpu);
  const StreamMetric& gpu_metric_spec = metric_for_backend(shape, Backend::Vulkan);
  const bool cpu_is_latency = cpu_metric_spec.is_latency;
  const bool primary_is_cpu = (shape.primary.backend == Backend::Cpu);

  for (int set = 0; set < plan.sets; ++set) {
    const ConditionResult* cpu_base = nullptr;
    const ConditionResult* gpu_base = nullptr;
    const ConditionResult* conc = nullptr;
    for (const auto& r : results) {
      if (r.set_index != set) continue;
      if (r.mode == "concurrent") {
        conc = &r;
        continue;
      }
      // A baseline is identified by the backend it actually measured, not by its mode
      // name, so `primary_only`/`aggressor_only` (KV mode) and `cpu_only`/`gpu_only`
      // (M2 mode) are handled by the same rule.
      if (!r.cpu_stats.by_metric.empty()) cpu_base = &r;
      if (!r.gpu_stats.by_metric.empty()) gpu_base = &r;
    }
    if (conc == nullptr) continue;

    auto median_of = [](const ConditionResult* r, Backend backend, const char* metric) -> double {
      if (r == nullptr) return 0.0;
      const StreamSummaries& stats = (backend == Backend::Cpu) ? r->cpu_stats : r->gpu_stats;
      const auto it = stats.by_metric.find(metric);
      return (it == stats.by_metric.end()) ? 0.0 : it->second.median;
    };

    const char* cpu_metric = cpu_metric_spec.metric.c_str();
    const char* gpu_metric = gpu_metric_spec.metric.c_str();

    RatioRow row;
    row.set = set;
    row.scenario = scenario;
    row.ratios = compute_ratios(median_of(cpu_base, Backend::Cpu, cpu_metric),
                                median_of(conc, Backend::Cpu, cpu_metric),
                                median_of(gpu_base, Backend::Vulkan, gpu_metric),
                                median_of(conc, Backend::Vulkan, gpu_metric), cpu_is_latency);
    row.wall_seconds = conc->wall_seconds;
    if (cpu_base != nullptr && gpu_base != nullptr) {
      const double e_cpu = cpu_base->run_energy_joules;
      const double e_gpu = gpu_base->run_energy_joules;
      if (e_cpu >= 0.0 && e_gpu >= 0.0) row.cpu_gpu_baseline_energy = e_cpu + e_gpu;
    }
    row.combined_energy = conc->run_energy_joules;
    row.clock_samples = conc->clocks.samples;

    if (cpu_base != nullptr) row.cpu_freq_baseline_mhz = cpu_base->clocks.cpu_freq_mean_mhz;
    row.cpu_freq_concurrent_mhz = conc->clocks.cpu_freq_mean_mhz;
    if (cpu_base != nullptr && gpu_base != nullptr) {
      row.gpu_sclk_baseline_mhz = gpu_base->clocks.has_gpu ? gpu_base->clocks.gpu_sclk_mean_mhz : 0.0;
    }
    row.gpu_sclk_concurrent_mhz = conc->clocks.has_gpu ? conc->clocks.gpu_sclk_mean_mhz : 0.0;

    // Clock accounting is a first-order heuristic: a memory-bound stream does not
    // scale linearly with frequency, so this bounds the explanation rather than
    // modelling it (docs/contention_methodology.md).
    if (row.cpu_freq_baseline_mhz > 0.0 && row.cpu_freq_concurrent_mhz > 0.0) {
      const ClockDecomposition clock = decompose_slowdown(
          row.ratios.cpu_slowdown, row.cpu_freq_baseline_mhz, row.cpu_freq_concurrent_mhz);
      row.cpu_clock_ratio = clock.clock_ratio;
      row.cpu_clock_expected_slowdown = clock.expected_slowdown;
      row.cpu_unexplained_slowdown = clock.unexplained_slowdown;
    }

    // Primary/secondary view (identical numbers, keyed by role).
    row.primary_baseline = primary_is_cpu ? row.ratios.cpu_baseline : row.ratios.gpu_baseline;
    row.primary_concurrent =
        primary_is_cpu ? row.ratios.cpu_concurrent : row.ratios.gpu_concurrent;
    row.primary_slowdown = primary_is_cpu ? row.ratios.cpu_slowdown : row.ratios.gpu_slowdown;
    row.secondary_baseline = primary_is_cpu ? row.ratios.gpu_baseline : row.ratios.cpu_baseline;
    row.secondary_concurrent =
        primary_is_cpu ? row.ratios.gpu_concurrent : row.ratios.cpu_concurrent;
    row.secondary_slowdown = primary_is_cpu ? row.ratios.gpu_slowdown : row.ratios.cpu_slowdown;
    // The decomposition follows the primary stream's own clock: the CPU policy frequency
    // for a CPU primary, the iGPU sclk for a GPU primary (a weaker link, since sclk is a
    // clock and not a throughput - recorded as such in contention.json).
    const double p_base_mhz =
        primary_is_cpu ? row.cpu_freq_baseline_mhz : row.gpu_sclk_baseline_mhz;
    const double p_conc_mhz =
        primary_is_cpu ? row.cpu_freq_concurrent_mhz : row.gpu_sclk_concurrent_mhz;
    const ClockDecomposition primary_clock =
        decompose_slowdown(row.primary_slowdown, p_base_mhz, p_conc_mhz);
    row.primary_clock_ratio = primary_clock.clock_ratio;
    row.primary_clock_expected_slowdown = primary_clock.expected_slowdown;
    row.primary_unexplained_slowdown = primary_clock.unexplained_slowdown;
    ratio_rows.push_back(row);
  }

  // ---- contention-summary.csv: every condition, every stream, every metric
  const fs::path summary_csv = fs::path(plan.out_dir) / "contention-summary.csv";
  const fs::path ratios_csv = fs::path(plan.out_dir) / "contention-ratios.csv";
  const fs::path json_path = fs::path(plan.out_dir) / "contention.json";
  std::error_code ec;
  fs::create_directories(plan.out_dir, ec);

  {
    std::ofstream out(summary_csv);
    if (!out) throw Error(ErrorCode::Runtime, "cannot write " + summary_csv.string());
    out << "scenario,set,order_index,condition,experiment_id,stream,metric,unit,n,median,mean,"
           "stdev,cv,min,max,wall_seconds,run_energy_joules,cpu_temp_c,gpu_temp_c,"
           "cpu_freq_mhz,gpu_sclk_mhz,warmup_wait_us,measured_skew_us,"
           "cpu_freq_at_start_mhz,gpu_sclk_at_start_mhz\n";
    for (const auto& r : results) {
      const StreamSummaries* streams[2] = {&r.cpu_stats, &r.gpu_stats};
      const char* names[2] = {"cpu", "gpu"};
      for (int i = 0; i < 2; ++i) {
        for (const auto& [metric, s] : streams[i]->by_metric) {
          out << scenario << ',' << r.set_index << ',' << r.order_index << ',' << r.mode << ','
              << r.experiment_id << ',' << names[i] << ',' << metric << ','
              << streams[i]->unit_of.at(metric) << ',' << s.n << ',' << s.median << ',' << s.mean
              << ',' << s.stdev << ',' << s.cv << ',' << s.min << ',' << s.max << ','
              << r.wall_seconds << ',' << r.run_energy_joules << ','
              << (r.thermal_before.has_cpu_temp ? r.thermal_before.cpu_temp_c : -1.0) << ','
              << (r.thermal_before.has_gpu_temp ? r.thermal_before.gpu_temp_c : -1.0) << ','
              << (r.thermal_before.has_cpu_freq ? r.thermal_before.cpu_freq_mhz : -1.0) << ','
              << (r.thermal_before.has_gpu_clocks ? r.thermal_before.gpu_sclk_mhz : -1.0) << ','
              << r.sync_warmup_wait_us << ',' << r.sync_measured_skew_us << ','
              << (r.thermal_measured_start.has_cpu_freq ? r.thermal_measured_start.cpu_freq_mhz
                                                        : -1.0)
              << ','
              << (r.thermal_measured_start.has_gpu_clocks
                      ? r.thermal_measured_start.gpu_sclk_mhz
                      : -1.0)
              << '\n';
        }
      }
    }
  }

  {
    std::ofstream out(ratios_csv);
    if (!out) throw Error(ErrorCode::Runtime, "cannot write " + ratios_csv.string());
    out << "scenario,set,cpu_metric_is_latency,cpu_baseline,cpu_concurrent,cpu_slowdown,"
           "gpu_baseline,gpu_concurrent,gpu_slowdown,combined_effective,interference_ratio,"
           "energy_baseline_joules,energy_concurrent_joules,cpu_freq_baseline_mhz,"
           "cpu_freq_concurrent_mhz,cpu_clock_ratio,cpu_clock_expected_slowdown,"
           "cpu_unexplained_slowdown,clock_samples,"
           "primary_stream,secondary_stream,primary_metric,secondary_metric,primary_baseline,"
           "primary_concurrent,primary_slowdown,secondary_baseline,secondary_concurrent,"
           "secondary_slowdown,primary_clock_ratio,clock_expected_slowdown,"
           "unexplained_slowdown\n";
    for (const auto& r : ratio_rows) {
      out << r.scenario << ',' << r.set << ',' << (cpu_is_latency ? 1 : 0) << ','
          << r.ratios.cpu_baseline << ',' << r.ratios.cpu_concurrent << ','
          << r.ratios.cpu_slowdown << ',' << r.ratios.gpu_baseline << ','
          << r.ratios.gpu_concurrent << ',' << r.ratios.gpu_slowdown << ','
          << r.ratios.combined_effective << ',' << r.ratios.interference_ratio << ','
          << r.cpu_gpu_baseline_energy << ',' << r.combined_energy << ','
          << r.cpu_freq_baseline_mhz << ',' << r.cpu_freq_concurrent_mhz << ','
          << r.cpu_clock_ratio << ',' << r.cpu_clock_expected_slowdown << ','
          << r.cpu_unexplained_slowdown << ',' << r.clock_samples << ','
          << shape.primary_label << ',' << shape.secondary_label << ',' << shape.primary.metric
          << ',' << shape.secondary.metric << ',' << r.primary_baseline << ','
          << r.primary_concurrent << ',' << r.primary_slowdown << ',' << r.secondary_baseline
          << ',' << r.secondary_concurrent << ',' << r.secondary_slowdown << ','
          << r.primary_clock_ratio << ',' << r.primary_clock_expected_slowdown << ','
          << r.primary_unexplained_slowdown << '\n';
    }
  }

  // ---- contention.json ---------------------------------------------------
  {
    std::ofstream out(json_path);
    if (!out) throw Error(ErrorCode::Runtime, "cannot write " + json_path.string());
    JsonWriter j(out);
    j.begin_object();
    j.begin_object("schema");
    j.field_str("name", "uma-membench/contention");
    j.field_str("version", "1.1");
    j.field_str("generator", "uma-bench");
    j.end_object();

    j.begin_object("scenario");
    j.field_str("label", scenario);
    j.field_int("sets", plan.sets);
    j.field_int("cooldown_ms", plan.cooldown_ms);
    j.field_bool("randomized_order", plan.randomize_order);
    j.field_uint("order_seed", plan.order_seed);
    j.begin_array("order");
    for (const auto& order : orders) {
      j.begin_array();
      for (const auto& mode : order) j.element_str(mode);
      j.end_array();
    }
    j.end_array();
    j.end_object();

    j.begin_object("streams");
    j.begin_object("cpu");
    j.field_str("workload", cli_name(plan.cpu.workload));
    j.field_int("threads", plan.cpu.threads);
    j.field_uint("working_set_bytes", plan.cpu.working_set_bytes);
    j.field_uint("stride_bytes", plan.cpu.stride_bytes);
    j.field_uint("seed", plan.cpu.seed);
    j.field_int("warmup", plan.cpu.warmup);
    j.field_int("repetitions", plan.cpu.repetitions);
    j.field_int("accumulators", plan.cpu.accumulators);
    j.end_object();
    j.begin_object("gpu");
    j.field_str("workload", cli_name(plan.gpu.workload));
    j.field_uint("working_set_bytes", plan.gpu.working_set_bytes);
    j.field_uint("stride_bytes", plan.gpu.stride_bytes);
    j.field_uint("seed", plan.gpu.seed);
    j.field_int("warmup", plan.gpu.warmup);
    j.field_int("repetitions", plan.gpu.repetitions);
    j.end_object();
    j.end_object();

    j.begin_object("gpu_probe");
    j.field_bool("device_found", probe.device_found);
    j.field_str("device_name", probe.device_name);
    j.field_str("driver_name", probe.driver_name);
    j.field_str("driver_info", probe.driver_info);
    j.field_bool("device_local_host_visible", probe.device_local_host_visible);
    j.field_str("reason", probe.reason);
    j.end_object();

    j.begin_object("stream_roles");
    j.field_str("primary", shape.primary_label);
    j.field_str("secondary", shape.secondary_label);
    j.field_str("primary_metric", shape.primary.metric);
    j.field_bool("primary_metric_is_latency", shape.primary.is_latency);
    j.field_str("secondary_metric", shape.secondary.metric);
    j.field_bool("secondary_metric_is_latency", shape.secondary.is_latency);
    j.field_str("role", shape.kv_op.empty() ? "memory-workload" : "kv-operation");
    j.end_object();

    if (kv_spec != nullptr) {
      // Recorded from the spec that ran and from the first condition that carried a KV
      // block, so the numbers here are observed, not re-derived from flags.
      const KvInfo* observed = nullptr;
      for (const auto& r : results) {
        if (r.outcome.has_kv) {
          observed = &r.outcome.kv;
          break;
        }
      }
      j.begin_object("kv_primary");
      j.field_str("op", cli_name(kv_spec->op));
      j.field_str("backend", std::string(to_string(kv_spec->backend)));
      j.field_str("profile", kv_profile);
      j.field_str("dtype", observed != nullptr ? observed->dtype
                                              : std::string(to_string(kv_spec->geometry.dtype)));
      j.field_str("access", observed != nullptr ? observed->access
                                               : std::string(to_string(kv_spec->access)));
      j.field_str("fp16_conv", observed != nullptr
                                    ? observed->fp16_conv
                                    : std::string(to_string(kv_spec->fp16_conv)));
      j.field_str("gpu_memory", std::string(to_string(kv_spec->gpu_memory)));
      j.field_int("vulkan_device_index", kv_spec->vulkan_device_index);
      j.field_uint("tokens", observed != nullptr ? observed->tokens : kv_spec->geometry.tokens);
      j.field_uint("blocks", observed != nullptr ? observed->blocks
                                                 : kv_spec->geometry.blocks());
      j.field_uint("pool_bytes",
                   observed != nullptr ? observed->pool_bytes : kv_spec->geometry.pool_bytes());
      j.field_uint("selected_blocks", observed != nullptr ? observed->selected_blocks : 0);
      j.field_num("selectivity",
                  observed != nullptr ? observed->selection_ratio : kv_spec->selection_ratio);
      j.field_str("reference_verification",
                  "every KV pass is compared against the single-threaded CPU reference; a "
                  "mismatch aborts before metadata.json is written (exit code 5)");
      j.end_object();
    }

    j.begin_array("conditions");
    for (const auto& r : results) {
      j.begin_object();
      j.field_int("set_index", r.set_index);
      j.field_int("order_index", r.order_index);
      j.field_str("mode", r.mode);
      j.field_str("experiment_id", r.experiment_id);
      j.field_num("wall_seconds", r.wall_seconds);
      j.field_num("run_energy_joules", r.run_energy_joules);
      j.field_num("warmup_wait_us", r.sync_warmup_wait_us);
      j.field_num("measured_skew_us", r.sync_measured_skew_us);
      j.field_num("cpu_temp_before_c", r.thermal_before.has_cpu_temp ? r.thermal_before.cpu_temp_c
                                                                    : -1.0);
      j.field_num("cpu_temp_after_c",
                  r.thermal_after.has_cpu_temp ? r.thermal_after.cpu_temp_c : -1.0);
      j.field_num("gpu_temp_before_c", r.thermal_before.has_gpu_temp ? r.thermal_before.gpu_temp_c
                                                                    : -1.0);
      j.field_num("gpu_temp_after_c",
                  r.thermal_after.has_gpu_temp ? r.thermal_after.gpu_temp_c : -1.0);
      j.field_num("cpu_freq_before_mhz",
                  r.thermal_before.has_cpu_freq ? r.thermal_before.cpu_freq_mhz : -1.0);
      j.field_num("cpu_freq_at_measured_start_mhz",
                  r.thermal_measured_start.has_cpu_freq ? r.thermal_measured_start.cpu_freq_mhz
                                                        : -1.0);
      j.field_num("gpu_sclk_at_measured_start_mhz",
                  r.thermal_measured_start.has_gpu_clocks
                      ? r.thermal_measured_start.gpu_sclk_mhz
                      : -1.0);
      j.field_num("cpu_temp_at_measured_start_c",
                  r.thermal_measured_start.has_cpu_temp
                      ? r.thermal_measured_start.cpu_temp_c
                      : -1.0);
      j.end_object();
    }
    j.end_array();

    j.begin_array("ratios");
    for (const auto& r : ratio_rows) {
      j.begin_object();
      j.field_int("set", r.set);
      j.field_bool("cpu_metric_is_latency", r.ratios.cpu_metric_is_latency);
      j.field_bool("defined", r.ratios.defined);
      j.field_num("cpu_baseline", r.ratios.cpu_baseline);
      j.field_num("cpu_concurrent", r.ratios.cpu_concurrent);
      j.field_num("cpu_slowdown", r.ratios.cpu_slowdown);
      j.field_num("gpu_baseline", r.ratios.gpu_baseline);
      j.field_num("gpu_concurrent", r.ratios.gpu_concurrent);
      j.field_num("gpu_slowdown", r.ratios.gpu_slowdown);
      j.field_num("combined_effective", r.ratios.combined_effective);
      j.field_num("interference_ratio", r.ratios.interference_ratio);
      j.field_num("energy_baseline_joules", r.cpu_gpu_baseline_energy);
      j.field_num("energy_concurrent_joules", r.combined_energy);
      j.begin_object("roles");
      j.field_str("stream", shape.primary_label);
      j.field_str("secondary_stream", shape.secondary_label);
      j.field_str("metric", shape.primary.metric);
      j.field_bool("metric_is_latency", shape.primary.is_latency);
      j.field_num("baseline", r.primary_baseline);
      j.field_num("concurrent", r.primary_concurrent);
      j.field_num("slowdown", r.primary_slowdown);
      j.field_str("secondary_metric", shape.secondary.metric);
      j.field_num("secondary_baseline", r.secondary_baseline);
      j.field_num("secondary_concurrent", r.secondary_concurrent);
      j.field_num("secondary_slowdown", r.secondary_slowdown);
      j.end_object();
      j.begin_object("clock_accounting");
      j.field_str("method", "first-order: expected slowdown = baseline_freq / concurrent_freq; "
                            "unexplained = observed / expected. Not a model.");
      j.field_num("cpu_freq_baseline_mhz", r.cpu_freq_baseline_mhz);
      j.field_num("cpu_freq_concurrent_mhz", r.cpu_freq_concurrent_mhz);
      j.field_num("cpu_clock_ratio", r.cpu_clock_ratio);
      j.field_num("cpu_clock_expected_slowdown", r.cpu_clock_expected_slowdown);
      j.field_num("cpu_unexplained_slowdown", r.cpu_unexplained_slowdown);
      j.field_num("gpu_sclk_baseline_mhz", r.gpu_sclk_baseline_mhz);
      j.field_num("gpu_sclk_concurrent_mhz", r.gpu_sclk_concurrent_mhz);
      j.field_num("primary_clock_ratio", r.primary_clock_ratio);
      j.field_num("clock_expected_slowdown", r.primary_clock_expected_slowdown);
      j.field_num("unexplained_slowdown", r.primary_unexplained_slowdown);
      j.end_object();
      j.end_object();
    }
    j.end_array();

    j.begin_array("notes");
    j.element_str("Ratios are associations between co-execution and throughput or latency. "
                  "They are not causal attributions.");
    j.element_str("No PMU counters are available to this process (perf_event_paranoid=2), so "
                  "no claim is made about DRAM controller bandwidth, bank conflicts or "
                  "stalls; only uncore-capable counters could establish those.");
    j.element_str("CPU and GPU metrics count different byte definitions "
                  "(docs/experiment_methodology.md); combined_effective is a sum of effective "
                  "rates, not a hardware limit.");
    j.element_str("Outliers are not removed from any raw data. summaries use every measured "
                  "repetition; a secondary robust analysis is available in the Python layer.");
    j.element_str("Thermal and clock values are point samples around each condition, not a "
                  "continuous trace; the cooldown is recorded but is not evidence of a "
                  "thermal steady state.");
    j.end_array();
    j.end_object();
    out << '\n';
  }

  // ---- console report ----------------------------------------------------
  std::printf("\n=== contention report: %s (primary: %s, secondary: %s)\n", scenario.c_str(),
              shape.primary_label.c_str(), shape.secondary_label.c_str());
  std::printf("%-4s %-9s %12s %12s %10s %12s %12s %10s %12s %s\n", "set", "metric",
              "cpu_base", "cpu_conc", "cpu_slow", "gpu_base", "gpu_conc", "gpu_slow",
              "combined", "interf");
  for (const auto& r : ratio_rows) {
    std::printf("%-4d %-9s %12.4f %12.4f %10.3f %12.4f %12.4f %10.3f %12.4f %8.3f\n", r.set,
                r.ratios.cpu_metric_is_latency ? "latency" : "GB/s", r.ratios.cpu_baseline,
                r.ratios.cpu_concurrent, r.ratios.cpu_slowdown, r.ratios.gpu_baseline,
                r.ratios.gpu_concurrent, r.ratios.gpu_slowdown, r.ratios.combined_effective,
                r.ratios.interference_ratio);
  }
  std::printf("\n%-4s %10s %10s %10s %10s %12s %12s %12s\n", "set", "primary_base",
              "primary_conc", "primary_slow", "2ry_slow", "clock_ratio", "clock_expect",
              "unexplained");
  for (const auto& r : ratio_rows) {
    std::printf("%-4d %10.4f %10.4f %10.3f %10.3f %12.3f %12.3f %12.3f\n", r.set,
                r.primary_baseline, r.primary_concurrent, r.primary_slowdown,
                r.secondary_slowdown, r.primary_clock_ratio, r.primary_clock_expected_slowdown,
                r.primary_unexplained_slowdown);
  }
  std::printf("\n%-4s %14s %14s %10s %16s %14s\n", "set", "cpu_MHz_base", "cpu_MHz_conc",
              "clock_ratio", "clock_expected_slow", "unexplained");
  for (const auto& r : ratio_rows) {
    std::printf("%-4d %14.0f %14.0f %10.3f %16.3f %14.3f\n", r.set, r.cpu_freq_baseline_mhz,
                r.cpu_freq_concurrent_mhz, r.cpu_clock_ratio, r.cpu_clock_expected_slowdown,
                r.cpu_unexplained_slowdown);
  }
  std::printf("\ninterpretation:\n");
  std::printf("  clock columns are sampled during the measured window (~2 ms interval);\n");
  std::printf("  primary/secondary columns are the same numbers as the cpu_*/gpu_* columns, "
              "keyed by the role each stream played in this run;\n");
  std::printf("  unexplained > 1 means the stream was slower than its own clock ratio "
              "explains, so something else is also acting\n");
  std::printf("  slowdown  >= 1.0 means slower than alone (throughput uses base/conc, latency "
              "uses conc/base)\n");
  std::printf("  interference = combined concurrent rate / sum of the two baseline rates "
              "(1.0 = no interference)\n");
  std::printf("  these are associations observed under co-execution, not causal attributions; "
              "no PMU counters are available to name a resource\n");
  std::printf("  outliers: none removed from raw data (see contention.json notes)\n");
  std::printf("\nwrote: %s, %s, %s\n", summary_csv.string().c_str(), ratios_csv.string().c_str(),
              json_path.string().c_str());
  return 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// KV primary stream (M6)
// ---------------------------------------------------------------------------
namespace {

/// Metric that represents the KV operation in a ratio. Top-k is one global ranking, so
/// latency is the only rate that means anything; every other op is a memory walk.
StreamMetric kv_primary_metric(const kv::Spec& spec) {
  if (spec.op == kv::Op::TopKSelection) {
    return StreamMetric{Backend::Cpu, "latency_us_per_selection", true};
  }
  return StreamMetric{spec.backend, "effective_bandwidth_gbps", false};
}

bool kv_runs_on_cpu(const ContentionPlan& plan) {
  return plan.kv.spec.backend == Backend::Cpu;
}

/// The aggressor stream: the GPU when the KV op runs on the CPU, the CPU when it runs on
/// the GPU. Each Config keeps its M2 meaning ("the stream that runs on this backend").
const Config& kv_aggressor_config(const ContentionPlan& plan) {
  return kv_runs_on_cpu(plan) ? plan.gpu : plan.cpu;
}

std::string kv_stream_label(const ContentionPlan& plan) {
  return std::string(kv_runs_on_cpu(plan) ? "cpu-kv:" : "gpu-kv:") +
         std::string(cli_name(plan.kv.spec.op));
}

double kv_selectivity_of(const kv::Spec& spec) {
  if (spec.selectivity > 0.0) return spec.selectivity;
  return static_cast<double>(spec.selected()) /
         static_cast<double>(std::max<std::uint64_t>(1, spec.geometry.blocks()));
}

/// Contention block of a KV condition: the M2 fields plus what the primary stream was.
ContentionInfo kv_info(const ContentionPlan& plan, const std::string& scenario,
                       const std::string& mode, int set, int order, int streams) {
  ContentionInfo info = base_info(plan, scenario, mode, set, order, streams);
  const kv::Spec& spec = plan.kv.spec;
  if (kv_runs_on_cpu(plan)) {
    info.cpu_workload = "kv:" + std::string(cli_name(spec.op));
    info.cpu_threads = spec.threads;
    info.cpu_working_set_bytes = spec.geometry.pool_bytes();
    info.cpu_stride_bytes = spec.geometry.block_bytes();
  } else {
    info.gpu_workload = "kv:" + std::string(cli_name(spec.op));
    info.gpu_working_set_bytes = spec.geometry.pool_bytes();
    info.gpu_stride_bytes = spec.geometry.block_bytes();
  }
  info.primary_stream = kv_stream_label(plan);
  info.secondary_stream = kv_runs_on_cpu(plan) ? "gpu" : "cpu";
  info.kv_op = std::string(cli_name(spec.op));
  info.kv_backend = std::string(to_string(spec.backend));
  info.kv_profile = plan.kv.profile_path;
  info.kv_tokens = spec.geometry.tokens;
  info.kv_pool_bytes = spec.geometry.pool_bytes();
  info.kv_selected_blocks = spec.selected();
  info.kv_selectivity = kv_selectivity_of(spec);
  return info;
}

/// Fills the sampled/measured fields of a KV condition's contention block. The KV driver
/// samples thermal state itself (the KV pass owns no thermal sampling).
void finish_kv_contention(ContentionInfo& info, const ThermalSample& before,
                          const ThermalSample& after, const ThermalSample& start,
                          const ClockSampler::Stats& clocks, const RunOutcome& outcome) {
  info.kv_reference_result = outcome.kv.reference_result;
  info.thermal_before = before;
  info.thermal_after = after;
  info.run_energy_joules = energy_delta_joules(before, after);
  apply_window(info, start, clocks);
}

/// `primary_only`: the KV operation with no aggressor.
ConditionResult run_kv_primary_condition(const ContentionPlan& plan, const ContentionInfo& info,
                                         const std::string& experiment_id,
                                         const HardwareSnapshot& hw) {
  StartGate gate(1);
  WindowSampler sampler;
  std::function<void()> hook = [&] {
    gate.arrive_and_wait();
    sampler.mark_measured_start();
  };
  kv::PassGates gates;
  gates.measured = hook;  // nothing to align before warm-up in a single-stream condition

  const ThermalSample before = sample_thermal();
  RunOutcome outcome;
  Config cfg;
  kv::run_kv_pass(plan.kv.spec, &gates, outcome, cfg);
  const ThermalSample after = sample_thermal();
  const ThermalSample start = sampler.start_sample();
  const ClockSampler::Stats clocks = sampler.finish();

  outcome.experiment_id = experiment_id;
  outcome.has_contention = true;
  ContentionInfo filled = info;
  finish_kv_contention(filled, before, after, start, clocks, outcome);
  outcome.contention = filled;

  cfg.experiment_id = experiment_id;
  cfg.out_dir = plan.out_dir;
  cfg.force = plan.force;
  const fs::path dir = ensure_output_dir(plan, experiment_id);
  write_results(dir.string(), cfg, hw, outcome);
  internal::print_summary(cfg, outcome, dir.string());

  ConditionResult result;
  result.mode = info.mode;
  result.set_index = info.set_index;
  result.order_index = info.order_index;
  result.experiment_id = experiment_id;
  result.outcome = std::move(outcome);
  fill_condition_from_outcome(result);
  return result;
}

/// `concurrent`: the KV operation and the aggressor released together by two shared
/// gates. Returns the merged outcome; `cfg_out` receives the Config the merged
/// experiment is written under (the KV config, so all conditions of a set agree).
RunOutcome run_kv_concurrent_once(const ContentionPlan& plan, const HardwareSnapshot& hw,
                                  const ContentionInfo& info, const std::string& experiment_id,
                                  double* measured_skew_us, Config* cfg_out) {
  const bool on_cpu = kv_runs_on_cpu(plan);
  Config aggressor = kv_aggressor_config(plan);
  aggressor.backend = on_cpu ? Backend::Vulkan : Backend::Cpu;

  StartGate warmup_gate(2);
  StartGate measured_gate(2);
  WindowSampler sampler;
  std::function<void()> warmup_hook = [&warmup_gate] { warmup_gate.arrive_and_wait(); };
  std::function<void()> measured_hook = [&] {
    measured_gate.arrive_and_wait();
    sampler.mark_measured_start();
  };
  kv::PassGates kv_gates{warmup_hook, measured_hook};

  RunOutcome kv_outcome;
  Config kv_cfg;
  std::vector<RunRecord> aggressor_rows;
  std::vector<std::string> aggressor_notes;
  std::string kv_error;
  std::string aggressor_error;
  ErrorCode kv_code = ErrorCode::Runtime;

  const ScopedTimer wall;
  const ThermalSample before = sample_thermal();

  std::thread kv_thread([&] {
    try {
      kv::run_kv_pass(plan.kv.spec, &kv_gates, kv_outcome, kv_cfg);
    } catch (const Error& e) {
      // Verification failures keep their code: main() turns ErrorCode::Verification into
      // exit 5, which is the "fail before write" contract for a KV pass.
      kv_error = e.what();
      kv_code = e.code();
      warmup_gate.abort();
      measured_gate.abort();
    } catch (const std::exception& e) {
      kv_error = e.what();
      warmup_gate.abort();
      measured_gate.abort();
    }
  });

  try {
    auto backend = make_backend(aggressor.backend, aggressor);
    const BackendStatus status = backend->status();
    if (!status.available) {
      throw Error(ErrorCode::BackendUnavailable,
                  std::string("aggressor backend unavailable: ") + status.detail);
    }
    std::uint64_t inner = 1;
    RunSpec spec;
    spec.cfg = &aggressor;
    spec.hw = &hw;
    spec.threads =
        on_cpu ? 1
               : aggressor.effective_threads(internal::stoi_or(hw.allowed_cpus, hw.cpu.logical_cpus));
    spec.notes = &aggressor_notes;
    spec.inner_passes = &inner;
    spec.gate_warmup = &warmup_hook;
    spec.gate_measured = &measured_hook;
    PinReport aggressor_pin;
    if (!on_cpu) spec.pin = &aggressor_pin;
    backend->run(spec, [&aggressor_rows](const RunRecord& r) { aggressor_rows.push_back(r); });
  } catch (const Error& e) {
    aggressor_error = e.what();
    warmup_gate.abort();
    measured_gate.abort();
  } catch (const std::exception& e) {
    aggressor_error = e.what();
    warmup_gate.abort();
    measured_gate.abort();
  }
  kv_thread.join();

  if (!kv_error.empty()) throw kv_stream_failure(kv_error, kv_code);
  if (!aggressor_error.empty()) {
    throw Error(ErrorCode::Runtime, "aggressor stream failed: " + aggressor_error);
  }
  if (measured_gate.arrivals() < 2) {
    throw Error(ErrorCode::Runtime,
                "only one stream reached the measured-phase gate; refusing to report a "
                "concurrent result");
  }

  const ThermalSample after = sample_thermal();
  const ThermalSample start = sampler.start_sample();
  const ClockSampler::Stats clocks = sampler.finish();
  if (measured_skew_us != nullptr) *measured_skew_us = measured_gate.skew_us();

  RunOutcome merged = std::move(kv_outcome);
  merged.records.insert(merged.records.end(), aggressor_rows.begin(), aggressor_rows.end());
  std::stable_sort(merged.records.begin(), merged.records.end(),
                   [](const RunRecord& a, const RunRecord& b) {
                     if (phase_rank(a.phase) != phase_rank(b.phase)) {
                       return phase_rank(a.phase) < phase_rank(b.phase);
                     }
                     if (a.backend != b.backend) return a.backend == Backend::Cpu;
                     if (a.run_index != b.run_index) return a.run_index < b.run_index;
                     return a.thread_id < b.thread_id;
                   });
  merged.experiment_id = experiment_id;
  merged.wall_seconds = wall.elapsed_s();
  merged.memory_required_bytes += required_memory_bytes(aggressor);
  merged.backend_detail = "concurrent: " + kv_stream_label(plan) + " + " +
                          std::string(to_string(aggressor.backend)) + " aggressor";
  for (const auto& n : aggressor_notes) merged.notes.push_back("aggressor: " + n);
  merged.notes.emplace_back("concurrent condition: both streams released by a shared gate "
                            "before their first measured repetition");
  merged.notes.emplace_back("primary stream is the KV operation (" + kv_stream_label(plan) +
                            "); the other stream is a sustained background aggressor");
  merged.notes.emplace_back("the KV stream's prepare/finalize rows (allocation, reference "
                            "run, verification) are kept and tagged with its backend");

  merged.has_contention = true;
  ContentionInfo filled = info;
  finish_kv_contention(filled, before, after, start, clocks, merged);
  filled.sync_warmup_wait_us = warmup_gate.skew_us();
  filled.sync_measured_skew_us = measured_gate.skew_us();
  merged.contention = filled;

  if (cfg_out != nullptr) {
    *cfg_out = kv_cfg;
    cfg_out->experiment_id = experiment_id;
    cfg_out->out_dir = plan.out_dir;
    cfg_out->force = plan.force;
  }
  return merged;
}

int run_kv_contention(const ContentionPlan& plan_in, const HardwareSnapshot& hw,
                      const GpuProbe& probe) {
  ContentionPlan plan = plan_in;
  const std::string scenario = scenario_label(plan);
  const bool on_cpu = kv_runs_on_cpu(plan);
  const bool gpu_available = probe.device_found && probe.device_local_host_visible;
  if (!on_cpu && !gpu_available) {
    throw Error(ErrorCode::BackendUnavailable,
                "kv contention: the KV operation was requested on the GPU but no usable "
                "device was found (" + probe.reason + ")");
  }
  const bool aggressor_available = on_cpu ? (plan.include_gpu && gpu_available) : true;
  const Config& aggressor = kv_aggressor_config(plan);

  // One physical pool: both streams' requirements are checked together against the
  // stricter configured budget and the 75 % availability rule.
  const std::uint64_t kv_bytes = plan.kv.spec.required_bytes();
  const std::uint64_t aggressor_bytes = required_memory_bytes(aggressor);
  const std::uint64_t needed = kv_bytes + (aggressor_available ? aggressor_bytes : 0);
  const std::uint64_t budget = std::min(plan.kv.spec.max_size_bytes, plan.cpu.max_size_bytes);
  if (needed > budget) {
    throw Error(ErrorCode::Config,
                "kv contention: the KV stream needs " + human_bytes(kv_bytes) +
                    " and the aggressor " + human_bytes(aggressor_bytes) +
                    ", above the configured memory budget of " + human_bytes(budget));
  }
  if (hw.memory.available_bytes != 0) {
    const auto limit = static_cast<std::uint64_t>(
        static_cast<double>(hw.memory.available_bytes) * kAvailableMemoryFraction);
    if (needed > limit) {
      throw Error(ErrorCode::Config,
                  "kv contention: both streams need " + human_bytes(needed) + " but only " +
                      human_bytes(hw.memory.available_bytes) + " is available (limit " +
                      human_bytes(limit) + "); reduce tokens, selectivity or the aggressor size");
    }
  }

  std::vector<std::string> modes{"primary_only"};
  if (aggressor_available) {
    modes.push_back("aggressor_only");
    modes.push_back("concurrent");
  }

  const kv::Spec& spec = plan.kv.spec;
  std::printf("contention scenario : %s\n", scenario.c_str());
  std::printf("kv primary stream   : op %s on %s, %s pool, %llu of %llu blocks selected\n",
              std::string(cli_name(spec.op)).c_str(),
              on_cpu ? "cpu" : "gpu", human_bytes(spec.geometry.pool_bytes()).c_str(),
              static_cast<unsigned long long>(spec.selected()),
              static_cast<unsigned long long>(spec.geometry.blocks()));
  std::printf("aggressor stream    : %s on %s, %s, threads %d\n",
              std::string(cli_name(aggressor.workload)).c_str(),
              on_cpu ? "gpu" : "cpu", human_bytes(aggressor.working_set_bytes).c_str(),
              on_cpu ? 1 : aggressor.threads);
  std::printf("profile             : %s\n",
              plan.kv.profile_path.empty() ? "<flags>" : plan.kv.profile_path.c_str());
  std::printf("conditions          : ");
  for (const auto& m : modes) std::printf("%s ", m.c_str());
  std::printf("| sets %d | cooldown %d ms | order %s (seed %llu)\n", plan.sets,
              plan.cooldown_ms, plan.randomize_order ? "randomised" : "fixed",
              static_cast<unsigned long long>(plan.order_seed));
  if (!aggressor_available) {
    std::fprintf(stderr,
                 "note: no GPU available for the background aggressor (%s); running the KV "
                 "primary stream alone. No aggressor or concurrent condition is recorded, "
                 "because none was measured.\n",
                 probe.reason.c_str());
  }

  std::vector<ConditionResult> results;
  std::vector<std::vector<std::string>> orders;

  for (int set = 0; set < plan.sets; ++set) {
    const std::vector<std::string> order =
        contention_order(modes, plan.randomize_order, plan.order_seed, set);
    orders.push_back(order);

    for (std::size_t idx = 0; idx < order.size(); ++idx) {
      const std::string& mode = order[idx];
      if (!results.empty()) sleep_ms(plan.cooldown_ms);

      const std::string experiment_id =
          internal::sanitize(scenario + "-" + mode + "-set" + std::to_string(set));
      ContentionInfo info = kv_info(plan, scenario, mode, set, static_cast<int>(idx),
                                    mode == "concurrent" ? 2 : 1);
      for (const auto& prev : results) {
        if (prev.set_index != set) continue;
        if (prev.mode == "primary_only") {
          if (on_cpu) {
            info.cpu_baseline_id = prev.experiment_id;
          } else {
            info.gpu_baseline_id = prev.experiment_id;
          }
        } else if (prev.mode == "aggressor_only") {
          if (on_cpu) {
            info.gpu_baseline_id = prev.experiment_id;
          } else {
            info.cpu_baseline_id = prev.experiment_id;
          }
        }
      }
      std::printf("\n--- set %d, order %zu: %s (%s)\n", set, idx, mode.c_str(),
                  experiment_id.c_str());

      ConditionResult result;
      result.mode = mode;
      result.set_index = set;
      result.order_index = static_cast<int>(idx);
      result.experiment_id = experiment_id;

      if (mode == "primary_only") {
        result = run_kv_primary_condition(plan, info, experiment_id, hw);
      } else if (mode == "aggressor_only") {
        result = run_single_stream_condition(plan, aggressor, info, experiment_id);
      } else {
        Config write_cfg;
        result.outcome = run_kv_concurrent_once(plan, hw, info, experiment_id,
                                                &result.sync_measured_skew_us, &write_cfg);
        const fs::path dir = ensure_output_dir(plan, experiment_id);
        write_results(dir.string(), write_cfg, hw, result.outcome);
        internal::print_summary(write_cfg, result.outcome, dir.string());
        fill_condition_from_outcome(result);
      }

      summarize_condition(result);
      results.push_back(std::move(result));
    }
  }

  ReportShape shape;
  shape.primary = kv_primary_metric(spec);
  shape.secondary = StreamMetric{aggressor.backend,
                                 primary_metric(aggressor.workload, aggressor.backend),
                                 aggressor.workload == Workload::PointerChase};
  shape.primary_label = kv_stream_label(plan);
  shape.secondary_label = on_cpu ? "gpu" : "cpu";
  shape.kv_op = std::string(cli_name(spec.op));
  return write_contention_report(plan, scenario, results, orders, probe, shape, &spec,
                                 plan.kv.profile_path);
}

}  // namespace

// ---------------------------------------------------------------------------
// config file
// ---------------------------------------------------------------------------
void apply_contention_kv(ContentionPlan& plan, const std::string& key,
                        const std::string& value) {
  auto lower = [](std::string v) {
    for (auto& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return v;
  };
  const std::string k = lower(key);

  auto to_int = [&k](const std::string& text) {
    try {
      std::size_t pos = 0;
      const long long parsed = std::stoll(text, &pos);
      if (pos != text.size()) throw std::invalid_argument("trailing");
      return static_cast<int>(parsed);
    } catch (const std::exception&) {
      throw Error(ErrorCode::Config,
                  "contention key '" + k + "' expects an integer, got '" + text + "'");
    }
  };
  auto to_bool = [&k, &lower](const std::string& text) {
    const std::string v = lower(text);
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    throw Error(ErrorCode::Config,
                "contention key '" + k + "' expects a boolean, got '" + text + "'");
  };

  if (k == "cpu_workload") {
    if (!parse_workload(lower(value), plan.cpu.workload)) {
      throw Error(ErrorCode::Config, "cpu_workload: unknown workload '" + value + "'");
    }
    plan.cpu.explicit_keys.push_back("workload");
  } else if (k == "cpu_size" || k == "cpu_working_set") {
    plan.cpu.working_set_bytes = parse_size(value, "cpu_size");
    plan.cpu.explicit_keys.push_back("working_set");
  } else if (k == "cpu_stride") {
    plan.cpu.stride_bytes = parse_size(value, "cpu_stride");
    plan.cpu.explicit_keys.push_back("stride");
  } else if (k == "cpu_seed") {
    plan.cpu.seed = static_cast<std::uint64_t>(parse_size(value, "cpu_seed"));
  } else if (k == "cpu_accumulators") {
    plan.cpu.accumulators = to_int(value);
  } else if (k == "gpu_workload") {
    if (!parse_workload(lower(value), plan.gpu.workload)) {
      throw Error(ErrorCode::Config, "gpu_workload: unknown workload '" + value + "'");
    }
    plan.gpu.explicit_keys.push_back("workload");
  } else if (k == "gpu_size" || k == "gpu_working_set") {
    plan.gpu.working_set_bytes = parse_size(value, "gpu_size");
    plan.gpu.explicit_keys.push_back("working_set");
  } else if (k == "gpu_stride") {
    plan.gpu.stride_bytes = parse_size(value, "gpu_stride");
    plan.gpu.explicit_keys.push_back("stride");
  } else if (k == "gpu_seed") {
    plan.gpu.seed = static_cast<std::uint64_t>(parse_size(value, "gpu_seed"));
  } else if (k == "threads") {
    plan.cpu.threads = to_int(value);
  } else if (k == "warmup") {
    plan.cpu.warmup = to_int(value);
    plan.gpu.warmup = plan.cpu.warmup;
  } else if (k == "repetitions") {
    plan.cpu.repetitions = to_int(value);
    plan.gpu.repetitions = plan.cpu.repetitions;
  } else if (k == "cooldown_ms") {
    plan.cooldown_ms = to_int(value);
  } else if (k == "sets") {
    plan.sets = to_int(value);
  } else if (k == "order_seed") {
    plan.order_seed = static_cast<std::uint64_t>(parse_size(value, "order_seed"));
  } else if (k == "randomize_order") {
    plan.randomize_order = to_bool(value);
  } else if (k == "scenario") {
    plan.scenario = value;
  } else if (k == "pin") {
    if (!parse_pin_policy(value, plan.cpu.pin)) {
      throw Error(ErrorCode::Config, "pin must be none|physical|compact, got '" + value + "'");
    }
  } else if (k == "out") {
    plan.out_dir = value;
  } else if (k == "force") {
    plan.force = to_bool(value);
  } else if (k == "kv_op") {
    if (!kv::parse_op(lower(value), plan.kv.spec.op)) {
      throw Error(ErrorCode::Config,
                  "kv_op expects scan|scoring|topk|gather|compact|quant|metadata, got '" + value +
                      "'");
    }
    plan.kv.enabled = true;
  } else if (k == "kv_backend") {
    const std::string v = lower(value);
    if (v == "cpu") {
      plan.kv.spec.backend = Backend::Cpu;
    } else if (v == "vulkan" || v == "gpu") {
      plan.kv.spec.backend = Backend::Vulkan;
    } else {
      throw Error(ErrorCode::Config, "kv_backend must be cpu|vulkan, got '" + value + "'");
    }
    plan.kv.enabled = true;
  } else if (k == "kv_profile") {
    plan.kv.spec = kv::load_profile_json(value);
    plan.kv.profile_path = value;
    plan.kv.enabled = true;
  } else if (k == "kv_tokens") {
    plan.kv.spec.geometry.tokens = parse_size(value, "kv_tokens");
    plan.kv.enabled = true;
  } else if (k == "kv_selectivity") {
    try {
      std::size_t pos = 0;
      const double v = std::stod(value, &pos);
      if (pos != value.size() || !(v > 0.0) || v > 1.0) throw std::invalid_argument("range");
      plan.kv.spec.selectivity = v;
      plan.kv.spec.selection_ratio = v;
      plan.kv.spec.selected_blocks = 0;
    } catch (const std::exception&) {
      throw Error(ErrorCode::Config,
                  "kv_selectivity expects a fraction in (0, 1], got '" + value + "'");
    }
    plan.kv.enabled = true;
  } else if (k == "kv_dtype") {
    if (!kv::parse_dtype(lower(value), plan.kv.spec.geometry.dtype)) {
      throw Error(ErrorCode::Config, "kv_dtype must be fp32|fp16, got '" + value + "'");
    }
  } else if (k == "kv_access") {
    if (!kv::parse_access(lower(value), plan.kv.spec.access)) {
      throw Error(ErrorCode::Config,
                  "kv_access must be sequential|strided|random, got '" + value + "'");
    }
  } else if (k == "fp16_conv" || k == "kv_fp16_conv") {
    if (!kv::parse_fp16_conv(lower(value), plan.kv.spec.fp16_conv)) {
      throw Error(ErrorCode::Config,
                  "fp16_conv must be auto|f16c|scalar, got '" + value + "'");
    }
  } else if (k == "gpu_memory" || k == "kv_gpu_memory") {
    if (!parse_gpu_memory(lower(value), plan.kv.spec.gpu_memory)) {
      throw Error(ErrorCode::Config,
                  "gpu_memory must be zero-copy|staged, got '" + value + "'");
    }
  } else if (k == "vulkan_device" || k == "kv_vulkan_device") {
    const int index = to_int(value);
    plan.kv.spec.vulkan_device_index = index;
    plan.gpu.vulkan_device_index = index;  // the aggressor honours the same explicit device
  } else {
    throw Error(ErrorCode::Config,
                "unknown contention config key '" + key +
                    "'; valid keys: cpu_workload cpu_size cpu_stride cpu_seed cpu_accumulators "
                    "gpu_workload gpu_size gpu_stride gpu_seed threads warmup repetitions "
                    "cooldown_ms sets order_seed randomize_order pin scenario out force "
                    "kv_op kv_backend kv_profile kv_tokens kv_selectivity kv_dtype kv_access "
                    "fp16_conv gpu_memory vulkan_device");
  }
}

void validate_contention_plan(ContentionPlan& plan) {
  plan.cpu.backend = Backend::Cpu;
  plan.gpu.backend = Backend::Vulkan;
  // Both streams run in the same process; the GPU heap requirement is checked
  // against the same budget as the CPU data, since it is one physical pool.
  plan.cpu.name = "contention-cpu-stream";
  plan.gpu.name = "contention-gpu-stream";
  validate(plan.cpu);
  validate(plan.gpu);
  if (plan.sets < 1) throw Error(ErrorCode::Usage, "sets must be >= 1");
  if (plan.cooldown_ms < 0) throw Error(ErrorCode::Usage, "cooldown_ms must be >= 0");
  if (plan.out_dir.empty()) throw Error(ErrorCode::Usage, "out directory must not be empty");
  if (plan.gpu.workload != Workload::StridedRead && plan.gpu.workload != Workload::SequentialRead &&
      plan.gpu.workload != Workload::RandomRead) {
    plan.gpu.warnings.emplace_back(
        std::string("gpu workload '") + std::string(cli_name(plan.gpu.workload)) +
        "' has no GPU kernel; the GPU conditions will be refused at run time rather than "
        "approximated by a different pattern");
  }
  if (plan.cpu.warmup != plan.gpu.warmup || plan.cpu.repetitions != plan.gpu.repetitions) {
    plan.cpu.warnings.emplace_back(
        "cpu and gpu streams use different warmup/repetition counts; the comparison assumes the "
        "same protocol on both sides");
  }

  if (!plan.kv.enabled) return;

  // ---- KV primary stream (M6) -------------------------------------------
  kv::validate(plan.kv.spec, "kv contention");
  const bool on_cpu = (plan.kv.spec.backend == Backend::Cpu);
  const bool on_gpu = !on_cpu;
  if (on_gpu && !kv::kv_gpu_supports(plan.kv.spec.op)) {
    // Distinguish "this binary has no Vulkan" from "this op has no GPU kernel": the two
    // need different fixes, and a misleading message wastes a measurement session.
    if (!build::kHaveVulkan) {
      throw Error(ErrorCode::BackendUnavailable,
                  "kv contention: this binary was built without Vulkan support, so no KV "
                  "operation can run on the GPU (rebuild without -DUMB_ENABLE_VULKAN=OFF)");
    }
    throw Error(ErrorCode::Config,
                std::string("kv contention: op '") + std::string(kv::cli_name(plan.kv.spec.op)) +
                    "' has no GPU kernel (supported on the GPU: scan, scoring, gather, compact, "
                    "quant); run it as a CPU KV stream or pick another op");
  }
  if (!plan.kv.spec.validate) {
    throw Error(ErrorCode::Config,
                "kv contention: reference verification must stay enabled (validate = true); a "
                "contention run may not report an unverified KV stream");
  }
  if (plan.sets < 3) {
    throw Error(ErrorCode::Usage,
                "kv contention: --sets must be >= 3 so the ordering and run-to-run variability "
                "are measurable (got " +
                    std::to_string(plan.sets) + ")");
  }
  // The aggressor is the opposite stream: sequential or random read, sustained, and sized
  // so it competes for the same memory rather than fitting in cache.
  Config& aggressor = on_cpu ? plan.gpu : plan.cpu;
  const std::string label = on_cpu ? "gpu" : "cpu";
  if (aggressor.workload != Workload::SequentialRead &&
      aggressor.workload != Workload::RandomRead) {
    throw Error(ErrorCode::Config,
                "kv contention: the " + label +
                    " aggressor must be sequential-read or random-read (got '" +
                    std::string(cli_name(aggressor.workload)) +
                    "'); a different pattern would not be a sustained streaming load");
  }
  if (on_cpu) {
    constexpr std::uint64_t kMinAggressor = 64ull << 20;
    constexpr std::uint64_t kMaxAggressor = 256ull << 20;
    if (aggressor.working_set_bytes < kMinAggressor ||
        aggressor.working_set_bytes > kMaxAggressor) {
      throw Error(ErrorCode::Config,
                  "kv contention: the GPU aggressor working set must be 64 MiB..256 MiB (got " +
                      human_bytes(aggressor.working_set_bytes) +
                      "); a smaller one would be cache-resident and stop competing for DRAM");
    }
  } else {
    if (aggressor.threads != 4 && aggressor.threads != 8) {
      throw Error(ErrorCode::Config,
                  "kv contention: the CPU aggressor must use 4 or 8 threads (got " +
                      std::to_string(aggressor.threads) +
                      "); 0 (all CPUs) would starve the GPU KV stream instead of competing");
    }
    if (aggressor.pin == PinPolicy::None) {
      aggressor.warnings.emplace_back(
          "the CPU aggressor is unpinned; workers can migrate between cores, so the "
          "co-execution effect is not attributable to a fixed CPU set (use --pin physical)");
    }
  }
  if (!plan.kv.profile_path.empty()) {
    // The profile is the source of the geometry; flags applied afterwards win, as in `kv`.
    plan.kv.spec.label = plan.kv.spec.label.empty() ? "kv-contention" : plan.kv.spec.label;
  }
}

void load_contention_config(ContentionPlan& plan, const std::string& path) {
  std::ifstream in(path);
  if (!in) throw Error(ErrorCode::Config, "cannot open contention config: " + path);

  auto trim = [](const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    const auto e = s.find_last_not_of(" \t\r\n");
    return (b == std::string::npos) ? std::string{} : s.substr(b, e - b + 1);
  };

  std::string line;
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const auto hash = line.find_first_of("#;");
    if (hash != std::string::npos) line.resize(hash);
    if (trim(line).empty()) continue;
    const auto eq = line.find('=');
    if (eq == std::string::npos) {
      throw Error(ErrorCode::Config,
                  path + ":" + std::to_string(lineno) + ": expected 'key = value'");
    }
    try {
      apply_contention_kv(plan, trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
    } catch (const Error& e) {
      throw Error(e.code(), path + ":" + std::to_string(lineno) + ": " + e.what());
    }
  }
}

std::string describe_contention_plan(const ContentionPlan& plan) {
  std::ostringstream os;
  os << "scenario      = " << scenario_label(plan) << '\n';
  os << "cpu stream    = " << cli_name(plan.cpu.workload) << ", "
     << human_bytes(plan.cpu.working_set_bytes) << ", stride " << plan.cpu.stride_bytes
     << " B, threads " << plan.cpu.threads << '\n';
  os << "gpu stream    = " << cli_name(plan.gpu.workload) << ", "
     << human_bytes(plan.gpu.working_set_bytes) << ", stride " << plan.gpu.stride_bytes << " B\n";
  os << "protocol      = " << plan.cpu.warmup << " warm-up + " << plan.cpu.repetitions
     << " measured repetitions per stream\n";
  os << "sets          = " << plan.sets << ", cooldown " << plan.cooldown_ms << " ms, order "
     << (plan.randomize_order ? "randomised" : "fixed") << " (seed " << plan.order_seed << ")\n";
  os << "out           = " << plan.out_dir << '\n';
  if (plan.kv.enabled) {
    const kv::Spec& spec = plan.kv.spec;
    os << "kv primary    = " << kv::cli_name(spec.op) << " on "
       << (spec.backend == Backend::Cpu ? "cpu" : "gpu") << ", "
       << spec.geometry.tokens << " tokens, " << human_bytes(spec.geometry.pool_bytes())
       << " pool, " << spec.selected() << " of " << spec.geometry.blocks() << " blocks\n";
    os << "kv aggressor  = "
       << cli_name(spec.backend == Backend::Cpu ? plan.gpu.workload : plan.cpu.workload) << " on "
       << (spec.backend == Backend::Cpu ? "gpu" : "cpu") << '\n';
    os << "kv profile    = " << (plan.kv.profile_path.empty() ? "<flags>" : plan.kv.profile_path)
       << '\n';
    os << "conditions    = primary_only, aggressor_only, concurrent (the last two need a usable "
          "GPU when the KV stream runs on the CPU)\n";
  }
  return os.str();
}

}  // namespace umb
