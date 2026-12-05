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
#include "umembench/serialize.h"
#include "umembench/stats.h"
#include "umembench/thermal.h"
#include "umembench/timing.h"
#include "umembench/types.h"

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
  os << cli_name(plan.cpu.workload) << "-cpu__" << cli_name(plan.gpu.workload) << "-gpu";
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
  std::mutex measured_sample_mutex;
  bool measured_sampled = false;
  ThermalSample measured_start_sample;
  ClockSampler clock_sampler;
  auto sample_at_measured_start = [&] {
    const std::lock_guard<std::mutex> lock(measured_sample_mutex);
    if (measured_sampled) return;
    measured_start_sample = sample_thermal();
    clock_sampler.start();  // samples until stop() below, i.e. across the measured window
    measured_sampled = true;
  };
  std::function<void()> cpu_warmup_gate = [&warmup_gate] { warmup_gate.arrive_and_wait(); };
  std::function<void()> gpu_warmup_gate = [&warmup_gate] { warmup_gate.arrive_and_wait(); };
  std::function<void()> cpu_measured_gate = [&] {
    measured_gate.arrive_and_wait();
    sample_at_measured_start();
  };
  std::function<void()> gpu_measured_gate = [&] {
    measured_gate.arrive_and_wait();
    sample_at_measured_start();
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

  outcome.contention.thermal_measured_start = measured_start_sample;
  outcome.contention.thermal_after = sample_thermal();
  const ClockSampler::Stats clocks = clock_sampler.stop();
  outcome.contention.clock_samples = clocks.samples;
  outcome.contention.cpu_freq_measured_mean_mhz = clocks.cpu_freq_mean_mhz;
  outcome.contention.cpu_freq_measured_min_mhz = clocks.cpu_freq_min_mhz;
  outcome.contention.cpu_freq_measured_max_mhz = clocks.cpu_freq_max_mhz;
  outcome.contention.has_gpu_clock_samples = clocks.has_gpu;
  outcome.contention.gpu_sclk_measured_mean_mhz = clocks.gpu_sclk_mean_mhz;
  outcome.contention.gpu_sclk_measured_min_mhz = clocks.gpu_sclk_min_mhz;
  outcome.contention.gpu_sclk_measured_max_mhz = clocks.gpu_sclk_max_mhz;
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
        const fs::path dir = fs::path(plan.out_dir) / experiment_id;
        std::error_code ec;
        if (fs::exists(dir, ec) && !plan.force) {
          throw Error(ErrorCode::Config, "output directory already exists: " + dir.string() +
                                             " (use --force to replace it)");
        }
        if (fs::exists(dir, ec)) fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
        if (ec) throw Error(ErrorCode::Config, "cannot create " + dir.string() + ": " + ec.message());
        result.thermal_before = result.outcome.contention.thermal_before;
        result.thermal_measured_start = result.outcome.contention.thermal_measured_start;
        result.thermal_after = result.outcome.contention.thermal_after;
        result.run_energy_joules = result.outcome.contention.run_energy_joules;
        result.wall_seconds = result.outcome.wall_seconds;
        result.sync_warmup_wait_us = result.outcome.contention.sync_warmup_wait_us;
        result.sync_measured_skew_us = result.outcome.contention.sync_measured_skew_us;
        result.clocks.samples = result.outcome.contention.clock_samples;
        result.clocks.cpu_freq_mean_mhz = result.outcome.contention.cpu_freq_measured_mean_mhz;
        result.clocks.cpu_freq_min_mhz = result.outcome.contention.cpu_freq_measured_min_mhz;
        result.clocks.cpu_freq_max_mhz = result.outcome.contention.cpu_freq_measured_max_mhz;
        result.clocks.has_gpu = result.outcome.contention.has_gpu_clock_samples;
        result.clocks.gpu_sclk_mean_mhz = result.outcome.contention.gpu_sclk_measured_mean_mhz;
        result.clocks.gpu_sclk_min_mhz = result.outcome.contention.gpu_sclk_measured_min_mhz;
        result.clocks.gpu_sclk_max_mhz = result.outcome.contention.gpu_sclk_measured_max_mhz;
        write_results(dir.string(), plan.cpu, hw, result.outcome);
        internal::print_summary(plan.cpu, result.outcome, dir.string());
      } else {
        Config cfg = (mode == "cpu_only") ? plan.cpu : plan.gpu;
        cfg.experiment_id = experiment_id;
        cfg.force = plan.force;
        cfg.out_dir = plan.out_dir;
        // A single-stream gate still samples the state at the start of the measured
        // window, so baselines and the concurrent condition are observed identically.
        StartGate baseline_gate(1);
        ThermalSample baseline_sample;
        ClockSampler baseline_clocks;
        bool baseline_sampled = false;
        std::function<void()> baseline_hook = [&] {
          baseline_gate.arrive_and_wait();
          if (!baseline_sampled) {
            baseline_sample = sample_thermal();
            baseline_clocks.start();
            baseline_sampled = true;
          }
        };
        RunOutcome outcome;
        internal::run_one(cfg, &outcome, &info, &experiment_id, &baseline_hook);
        const ClockSampler::Stats clocks = baseline_clocks.stop();
        outcome.contention.clock_samples = clocks.samples;
        outcome.contention.cpu_freq_measured_mean_mhz = clocks.cpu_freq_mean_mhz;
        outcome.contention.cpu_freq_measured_min_mhz = clocks.cpu_freq_min_mhz;
        outcome.contention.cpu_freq_measured_max_mhz = clocks.cpu_freq_max_mhz;
        outcome.contention.has_gpu_clock_samples = clocks.has_gpu;
        outcome.contention.gpu_sclk_measured_mean_mhz = clocks.gpu_sclk_mean_mhz;
        outcome.contention.gpu_sclk_measured_min_mhz = clocks.gpu_sclk_min_mhz;
        outcome.contention.gpu_sclk_measured_max_mhz = clocks.gpu_sclk_max_mhz;
        result.outcome = std::move(outcome);
        result.thermal_before = result.outcome.contention.thermal_before;
        result.thermal_measured_start = baseline_sampled ? baseline_sample
                                                        : result.outcome.contention.thermal_measured_start;
        result.thermal_after = result.outcome.contention.thermal_after;
        result.run_energy_joules = result.outcome.contention.run_energy_joules;
        result.wall_seconds = result.outcome.wall_seconds;
        result.sync_warmup_wait_us = result.outcome.contention.sync_warmup_wait_us;
        result.sync_measured_skew_us = result.outcome.contention.sync_measured_skew_us;
        result.clocks.samples = result.outcome.contention.clock_samples;
        result.clocks.cpu_freq_mean_mhz = result.outcome.contention.cpu_freq_measured_mean_mhz;
        result.clocks.cpu_freq_min_mhz = result.outcome.contention.cpu_freq_measured_min_mhz;
        result.clocks.cpu_freq_max_mhz = result.outcome.contention.cpu_freq_measured_max_mhz;
        result.clocks.has_gpu = result.outcome.contention.has_gpu_clock_samples;
        result.clocks.gpu_sclk_mean_mhz = result.outcome.contention.gpu_sclk_measured_mean_mhz;
        result.clocks.gpu_sclk_min_mhz = result.outcome.contention.gpu_sclk_measured_min_mhz;
        result.clocks.gpu_sclk_max_mhz = result.outcome.contention.gpu_sclk_measured_max_mhz;
      }

      if (mode == "cpu_only") {
        result.cpu_stats = summarize_measured(result.outcome, Backend::Cpu);
      } else if (mode == "gpu_only") {
        result.gpu_stats = summarize_measured(result.outcome, Backend::Vulkan);
      } else {
        result.cpu_stats = summarize_measured(result.outcome, Backend::Cpu);
        result.gpu_stats = summarize_measured(result.outcome, Backend::Vulkan);
      }
      results.push_back(std::move(result));
    }
  }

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
  };
  std::vector<RatioRow> ratio_rows;
  const bool cpu_is_latency = (plan.cpu.workload == Workload::PointerChase);

  for (int set = 0; set < plan.sets; ++set) {
    const ConditionResult* cpu_base = nullptr;
    const ConditionResult* gpu_base = nullptr;
    const ConditionResult* conc = nullptr;
    for (const auto& r : results) {
      if (r.set_index != set) continue;
      if (r.mode == "cpu_only") cpu_base = &r;
      if (r.mode == "gpu_only") gpu_base = &r;
      if (r.mode == "concurrent") conc = &r;
    }
    if (conc == nullptr) continue;

    auto median_of = [](const ConditionResult* r, Backend backend, const char* metric) -> double {
      if (r == nullptr) return 0.0;
      const StreamSummaries& stats = (backend == Backend::Cpu) ? r->cpu_stats : r->gpu_stats;
      const auto it = stats.by_metric.find(metric);
      return (it == stats.by_metric.end()) ? 0.0 : it->second.median;
    };

    const char* cpu_metric = primary_metric(plan.cpu.workload, Backend::Cpu);
    const char* gpu_metric = primary_metric(plan.gpu.workload, Backend::Vulkan);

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
      row.cpu_clock_ratio = row.cpu_freq_concurrent_mhz / row.cpu_freq_baseline_mhz;
      row.cpu_clock_expected_slowdown = 1.0 / row.cpu_clock_ratio;
      if (row.cpu_clock_expected_slowdown > 0.0) {
        row.cpu_unexplained_slowdown = row.ratios.cpu_slowdown / row.cpu_clock_expected_slowdown;
      }
    }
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
    for (auto& r : results) {
      StreamSummaries* streams[2] = {&r.cpu_stats, &r.gpu_stats};
      const char* names[2] = {"cpu", "gpu"};
      for (int i = 0; i < 2; ++i) {
        for (const auto& [metric, s] : streams[i]->by_metric) {
          out << scenario << ',' << r.set_index << ',' << r.order_index << ',' << r.mode << ','
              << r.experiment_id << ',' << names[i] << ',' << metric << ','
              << streams[i]->unit_of[metric] << ',' << s.n << ',' << s.median << ',' << s.mean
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
           "cpu_unexplained_slowdown,clock_samples\n";
    for (const auto& r : ratio_rows) {
      out << r.scenario << ',' << r.set << ',' << (cpu_is_latency ? 1 : 0) << ','
          << r.ratios.cpu_baseline << ',' << r.ratios.cpu_concurrent << ','
          << r.ratios.cpu_slowdown << ',' << r.ratios.gpu_baseline << ','
          << r.ratios.gpu_concurrent << ',' << r.ratios.gpu_slowdown << ','
          << r.ratios.combined_effective << ',' << r.ratios.interference_ratio << ','
          << r.cpu_gpu_baseline_energy << ',' << r.combined_energy << ','
          << r.cpu_freq_baseline_mhz << ',' << r.cpu_freq_concurrent_mhz << ','
          << r.cpu_clock_ratio << ',' << r.cpu_clock_expected_slowdown << ','
          << r.cpu_unexplained_slowdown << ',' << r.clock_samples << '\n';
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
    j.field_str("version", "1.0");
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
  std::printf("\n=== contention report: %s\n", scenario.c_str());
  std::printf("%-4s %-9s %12s %12s %10s %12s %12s %10s %12s %s\n", "set", "metric", "cpu_base",
              "cpu_conc", "cpu_slow", "gpu_base", "gpu_conc", "gpu_slow", "combined", "interf");
  for (const auto& r : ratio_rows) {
    std::printf("%-4d %-9s %12.4f %12.4f %10.3f %12.4f %12.4f %10.3f %12.4f %8.3f\n", r.set,
                r.ratios.cpu_metric_is_latency ? "latency_ns" : "GB/s", r.ratios.cpu_baseline,
                r.ratios.cpu_concurrent, r.ratios.cpu_slowdown, r.ratios.gpu_baseline,
                r.ratios.gpu_concurrent, r.ratios.gpu_slowdown, r.ratios.combined_effective,
                r.ratios.interference_ratio);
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
  } else {
    throw Error(ErrorCode::Config,
                "unknown contention config key '" + key +
                    "'; valid keys: cpu_workload cpu_size cpu_stride cpu_seed cpu_accumulators "
                    "gpu_workload gpu_size gpu_stride gpu_seed threads warmup repetitions "
                    "cooldown_ms sets order_seed randomize_order pin scenario out force");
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
  return os.str();
}

}  // namespace umb
