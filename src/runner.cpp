#include "umembench/runner.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "umembench/backend.h"
#include "umembench/error.h"
#include "umembench/hardware.h"
#include "umembench/serialize.h"
#include "umembench/stats.h"
#include "umembench/timing.h"
#include "umembench/version.h"
#include "internal_util.h"
#include "umembench/thermal.h"

namespace fs = std::filesystem;

namespace umb {
namespace internal {

std::string sanitize(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                    c == '-' || c == '_' || c == '.';
    out.push_back(ok ? c : '-');
  }
  return out;
}

std::uint32_t fnv1a(std::string_view s) {
  std::uint32_t h = 2166136261u;
  for (char c : s) {
    h ^= static_cast<std::uint8_t>(c);
    h *= 16777619u;
  }
  return h;
}

/// Experiment ids are unique (timestamp) *and* self-describing (parameters), so a
/// results directory can be triaged without opening metadata.json.
std::string make_experiment_id(const Config& cfg, const HardwareSnapshot& hw) {
  std::string ts = now_utc_iso8601();
  ts.erase(std::remove_if(ts.begin(), ts.end(), [](char c) { return c == '-' || c == ':'; }),
           ts.end());
  if (!ts.empty() && ts.back() == 'Z') ts.pop_back();
  const auto dot = ts.find('.');
  if (dot != std::string::npos) ts.resize(dot);

  std::ostringstream key;
  key << to_string(cfg.workload) << '|' << to_string(cfg.pattern) << '|' << cfg.working_set_bytes
      << '|' << cfg.stride_bytes << '|' << cfg.threads << '|' << cfg.warmup << '|'
      << cfg.repetitions << '|' << cfg.seed << '|' << to_string(cfg.backend) << '|'
      // Configuration fields that change what is measured must be part of the identity,
      // otherwise two different runs collide on one directory and one silently replaces
      // the other.
      << cfg.accumulators << '|' << to_string(cfg.pin) << '|'
      << hw.cpu.model_name << '|' << hw.kernel_release;
  char hash[16];
  std::snprintf(hash, sizeof(hash), "%06x", fnv1a(key.str()) & 0xFFFFFFu);

  std::ostringstream id;
  id << ts << '-' << cli_name(cfg.workload) << '-' << human_bytes(cfg.working_set_bytes) << '-'
     << cfg.stride_bytes << 'B';
  if (cfg.pin != PinPolicy::None) id << "-pin" << to_string(cfg.pin);
  id << '-' << hash;
  return sanitize(id.str());
}

int stoi_or(const std::string& text, int fallback) {
  try {
    return std::stoi(text);
  } catch (const std::exception&) {
    return fallback;
  }
}

void print_summary(const Config& cfg, const RunOutcome& outcome, const std::string& dir) {
  std::map<std::string, std::vector<double>> by_metric;
  std::map<std::string, std::string> unit_of;
  const bool two_streams = outcome.has_contention && outcome.contention.streams > 1;
  for (const auto& rec : outcome.records) {
    if (rec.phase != Phase::Measured || rec.thread_id != -1) continue;
    for (const auto& m : rec.metrics) {
      const std::string key =
          two_streams ? (std::string(to_string(rec.backend)) + "/" + m.metric) : m.metric;
      by_metric[key].push_back(m.value);
      unit_of[key] = m.unit;
    }
  }

  std::printf("experiment : %s\n", outcome.experiment_id.c_str());
  std::printf("backend    : %s  (%s)\n", std::string(to_string(outcome.backend_used)).c_str(),
              outcome.backend_detail.c_str());
  std::printf("workload   : %s / %s  (%s)\n", std::string(cli_name(cfg.workload)).c_str(),
              std::string(to_string(cfg.pattern)).c_str(),
              std::string(to_string(cfg.workload)).c_str());
  std::printf("working set: %s, stride %llu B, elements %llu, threads %d\n",
              human_bytes(cfg.working_set_bytes).c_str(),
              static_cast<unsigned long long>(cfg.stride_bytes),
              static_cast<unsigned long long>(outcome.elements), outcome.threads);
  std::printf("protocol   : %d warm-up + %d measured repetitions, %llu pass(es) per repetition\n",
              cfg.warmup, cfg.repetitions, static_cast<unsigned long long>(outcome.inner_passes));
  std::printf("transfer   : %s\n",
              transfer_definition_for(cfg.workload, outcome.backend_used).c_str());
  std::printf("\n%-26s %-6s %4s %13s %13s %13s %13s %13s\n", "metric", "unit", "n", "median", "mean",
              "stdev", "min", "max");
  for (const auto& [metric, values] : by_metric) {
    const Summary s = summarize(values);
    std::printf("%-26s %-6s %4zu %13.6g %13.6g %13.6g %13.6g %13.6g\n", metric.c_str(),
                unit_of[metric].c_str(), s.n, s.median, s.mean, s.stdev, s.min, s.max);
  }
  std::printf("\nerrors/notes:\n");
  for (const auto& n : outcome.notes) std::printf("  - %s\n", n.c_str());
  for (const auto& w : cfg.warnings) std::printf("  - warning: %s\n", w.c_str());
  std::printf("\nwrote: %s/{metadata.json,raw.csv,summary.csv}\n", dir.c_str());
}

/// Applies the run-time memory policy. The policy cap is a config value; the
/// availability guard needs discovery, so it lives here rather than in validate().
void check_memory_policy(const Config& cfg, const HardwareSnapshot& hw,
                         std::uint64_t extra_required_bytes) {
  const std::uint64_t required = required_memory_bytes(cfg) + extra_required_bytes;
  if (required > cfg.max_size_bytes) {
    throw Error(ErrorCode::Config,
                "run requires " + human_bytes(required) + " but the memory budget is " +
                    human_bytes(cfg.max_size_bytes) + " (raise deliberately with --max-size)");
  }
  const std::uint64_t available = hw.memory.available_bytes;
  if (available != 0) {
    const auto limit = static_cast<std::uint64_t>(
        static_cast<double>(available) * kAvailableMemoryFraction);
    if (required > limit) {
      throw Error(ErrorCode::Config,
                  "combined run requires " + human_bytes(required) + " but only " +
                      human_bytes(available) + " is available and this tool refuses to use more "
                      "than " + std::to_string(static_cast<int>(kAvailableMemoryFraction * 100)) +
                      "% of it (" + human_bytes(limit) +
                      "). Lower --size/--size-mb, or close other applications.");
    }
  }
}

int run_one(Config& cfg, RunOutcome* out, const ContentionInfo* contention,
            const std::string* forced_experiment_id);

std::string sweep_id_for(const Config& base, std::uint64_t size) {
  if (base.experiment_id.empty()) return {};
  return sanitize(base.experiment_id + "-" + human_bytes(size));
}

}  // namespace internal

std::string describe_backends() {
  const Config cfg = default_config();
  std::ostringstream os;
  for (const Backend kind : {Backend::Cpu, Backend::Vulkan}) {
    const auto backend = make_backend(kind, cfg);
    const BackendStatus st = backend->status();
    os << to_string(kind) << ": " << (st.available ? "available" : "UNAVAILABLE") << " - "
       << st.detail << '\n';
  }
  return os.str();
}

std::string describe_hardware() {
  const HardwareSnapshot hw = discover_hardware();
  const GpuProbe gpu = probe_gpu(default_config());
  std::ostringstream os;
  os << "host        : " << hw.hostname << " (" << hw.machine << ")\n";
  os << "os          : " << hw.os_pretty_name << "\n";
  os << "kernel      : " << hw.kernel_release << "\n";
  os << "cpu         : " << hw.cpu.model_name << " family " << hw.cpu.family << " model "
     << hw.cpu.model << " stepping " << hw.cpu.stepping << "\n";
  os << "cores       : " << hw.cpu.physical_cores << " physical / " << hw.cpu.logical_cpus
     << " logical (allowed: " << hw.allowed_cpus << ")\n";
  os << "caches      : ";
  for (const auto& c : hw.cpu.caches) {
    os << c.level << '=' << human_bytes(c.size_bytes) << "x" << c.instances << ' ';
  }
  os << "\n";
  os << "frequency   : governor=" << hw.cpu.scaling_governor
     << " epp=" << hw.cpu.energy_performance_preference << " driver=" << hw.cpu.scaling_driver
     << " boost=" << hw.cpu.boost << " (" << hw.cpu.min_freq_khz << ".." << hw.cpu.max_freq_khz
     << " kHz)\n";
  os << "memory      : total=" << human_bytes(hw.memory.total_bytes)
     << " available=" << human_bytes(hw.memory.available_bytes)
     << " numa_nodes=" << hw.memory.numa_nodes << "\n";
  os << "thp         : " << hw.memory.transparent_hugepage << "\n";
  for (const auto& c : hw.gpu_cards) {
    os << "gpu sysfs   : " << c.card << " vendor=" << c.vendor_id << " device=" << c.device_id
       << " vram=" << human_bytes(c.vram_total_bytes) << " gtt=" << human_bytes(c.gtt_total_bytes)
       << "\n";
  }
  os << "vulkan      : " << (gpu.device_found ? "device found" : "unavailable") << " - "
     << (gpu.device_found ? gpu.device_name + " (" + gpu.driver_name + " " + gpu.driver_info + ")"
                          : gpu.reason)
     << "\n";
  if (gpu.device_found) {
    os << "vulkan mem  : device_local_host_visible=" << (gpu.device_local_host_visible ? "yes" : "no")
       << " bytes=" << gpu.device_local_host_visible_bytes << "\n";
  }
  os << "kernel cmd  : " << hw.kernel_cmdline << "\n";
  return os.str();
}

namespace internal {

int run_one(Config& cfg, RunOutcome* out, const ContentionInfo* contention,
            const std::string* forced_experiment_id, std::function<void()>* measured_gate) {
  validate(cfg);

  const ScopedTimer wall;
  RunOutcome outcome;
  outcome.backend_requested = cfg.backend;
  outcome.started_utc = now_utc_iso8601();

  HardwareSnapshot hw = discover_hardware();
  check_memory_policy(cfg, hw);
  outcome.gpu = probe_gpu(cfg);
  outcome.memory_required_bytes = required_memory_bytes(cfg);
  outcome.memory_budget_bytes = cfg.max_size_bytes;
  outcome.memory_available_bytes = hw.memory.available_bytes;
  outcome.elements = element_count(cfg.working_set_bytes, cfg.stride_bytes);
  outcome.accumulators = cfg.accumulators;
  const int allowed = hw.allowed_cpus.empty() ? hw.cpu.logical_cpus
                                              : stoi_or(hw.allowed_cpus, hw.cpu.logical_cpus);
  int threads = cfg.effective_threads(allowed);

  auto cpu_backend = make_backend(Backend::Cpu, cfg);
  auto gpu_backend = make_backend(Backend::Vulkan, cfg);
  outcome.probes.emplace_back("cpu", cpu_backend->status());
  outcome.probes.emplace_back("vulkan", gpu_backend->status());

  Backend chosen = cfg.backend;
  if (chosen == Backend::Auto) {
    chosen = Backend::Cpu;
    outcome.notes.emplace_back(
        "backend=auto resolved to cpu: the CPU memory workloads are host-memory bound; select "
        "backend=vulkan explicitly to measure the integrated GPU");
  }
  IBackend* backend = (chosen == Backend::Cpu) ? cpu_backend.get() : gpu_backend.get();
  const BackendStatus status = backend->status();
  if (!status.available) {
    throw Error(ErrorCode::BackendUnavailable,
                "backend '" + std::string(to_string(chosen)) + "' is unavailable: " + status.detail);
  }

  if (chosen == Backend::Vulkan) {
    if (cfg.threads > 1) {
      outcome.notes.emplace_back("requested threads=" + std::to_string(cfg.threads) +
                                 " recorded as 1: the GPU backend uses one command queue");
    }
    threads = 1;
    outcome.threads_note = "single command queue; per-thread rows are not emitted for this backend";
  } else {
    outcome.threads_note = "worker threads shard the working set";
  }
  // Counted bytes depend on the backend: the CPU counts 8 B per element, the GPU kernel
  // reads one 32-bit word per node (4 B). Recording the CPU rule for a GPU run made
  // metadata.workload.bytes_transferred_per_pass contradict the rows' own
  // `useful_bytes` metric.
  outcome.bytes_per_pass =
      (chosen == Backend::Vulkan)
          ? (cfg.working_set_bytes / std::max<std::uint64_t>(1, cfg.stride_bytes)) * 4
          : counted_bytes_per_pass(cfg.workload, cfg.working_set_bytes, cfg.stride_bytes);
  outcome.backend_used = chosen;
  outcome.backend_detail = status.detail;
  outcome.threads = threads;
  if (forced_experiment_id != nullptr) {
    outcome.experiment_id = *forced_experiment_id;
  } else {
    outcome.experiment_id =
        cfg.experiment_id.empty() ? make_experiment_id(cfg, hw) : sanitize(cfg.experiment_id);
  }
  if (contention != nullptr) {
    outcome.has_contention = true;
    outcome.contention = *contention;
  }

  const fs::path dir = fs::path(cfg.out_dir) / outcome.experiment_id;
  std::error_code ec;
  if (fs::exists(dir, ec)) {
    if (!cfg.force) {
      throw Error(ErrorCode::Config, "output directory already exists: " + dir.string() +
                                         " (use --force to replace it)");
    }
    fs::remove_all(dir, ec);
    if (ec) throw Error(ErrorCode::Config, "cannot clear " + dir.string() + ": " + ec.message());
  }
  fs::create_directories(dir, ec);
  if (ec) throw Error(ErrorCode::Config, "cannot create " + dir.string() + ": " + ec.message());

  RunSpec spec;
  spec.cfg = &cfg;
  spec.hw = &hw;
  spec.threads = threads;
  spec.notes = &outcome.notes;
  spec.inner_passes = &outcome.inner_passes;
  spec.gate_measured = measured_gate;
  PinReport pin_report;
  spec.pin = &pin_report;
  spec.gpu = &outcome.gpu;
  outcome.has_thermal = true;
  outcome.thermal_before = sample_thermal();
  if (outcome.has_contention) outcome.contention.thermal_before = outcome.thermal_before;
  backend->run(spec, [&outcome](const RunRecord& rec) { outcome.records.push_back(rec); });
  if (!pin_report.requested.empty() || pin_report.policy != "none") {
    outcome.has_cpu_pin = true;
    outcome.cpu_pin = pin_report;
  }
  outcome.thermal_after = sample_thermal();
  outcome.run_energy_joules = energy_delta_joules(outcome.thermal_before, outcome.thermal_after);
  if (outcome.has_contention) {
    outcome.contention.thermal_after = sample_thermal();
    outcome.contention.run_energy_joules =
        energy_delta_joules(outcome.contention.thermal_before, outcome.contention.thermal_after);
  }

  outcome.finished_utc = now_utc_iso8601();
  outcome.wall_seconds = wall.elapsed_s();
  write_results(dir.string(), cfg, hw, outcome);
  print_summary(cfg, outcome, dir.string());
  if (out != nullptr) *out = std::move(outcome);
  return 0;
}

}  // namespace internal

int run_experiment(Config cfg) {
  Config local = std::move(cfg);
  return internal::run_one(local, nullptr);
}

std::vector<std::uint64_t> sweep_preset_sizes(std::string_view preset, std::uint64_t stride,
                                              std::uint64_t max_size) {
  if (preset != "caches" && preset != "cache") {
    throw Error(ErrorCode::Usage,
                "unknown sweep preset '" + std::string(preset) +
                    "'; available presets: caches (sizes derived from the discovered hierarchy)");
  }
  const HardwareSnapshot hw = discover_hardware();
  std::vector<std::uint64_t> candidates;
  for (const auto& c : hw.cpu.caches) {
    if (c.size_bytes == 0) continue;
    if (c.level == "L1d") {
      candidates.push_back(c.size_bytes / 2);
      candidates.push_back(c.size_bytes);
    } else if (c.level == "L2") {
      candidates.push_back(c.size_bytes);
    } else if (c.level == "L3") {
      candidates.push_back(c.size_bytes);
      candidates.push_back(c.size_bytes * 2);
      candidates.push_back(c.size_bytes * 4);
    }
  }
  if (candidates.empty()) {
    throw Error(ErrorCode::Config,
                "cache sweep preset needs a readable cache hierarchy; none was discovered "
                "(use an explicit --sweep list instead)");
  }
  candidates.push_back(256ull << 20);  // one clearly DRAM-resident point

  std::vector<std::uint64_t> sizes;
  for (std::uint64_t size : candidates) {
    size = (size / stride) * stride;  // keep working_set a multiple of stride
    if (size < 4096 || size > max_size) continue;
    sizes.push_back(size);
  }
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (sizes.empty()) {
    throw Error(ErrorCode::Config,
                "no cache-derived sweep size fits the memory budget (" + human_bytes(max_size) + ")");
  }
  return sizes;
}

int run_sweep(Config base, const std::vector<std::uint64_t>& sizes, bool skip_over_budget) {
  if (sizes.empty()) throw Error(ErrorCode::Usage, "--sweep needs at least one size");

  std::vector<SweepRow> rows;
  std::vector<std::vector<double>> row_values;
  std::vector<std::uint64_t> completed;
  fs::path out_dir = base.out_dir;

  for (const std::uint64_t size : sizes) {
    Config cfg = base;
    cfg.working_set_bytes = size;
    cfg.experiment_id = internal::sweep_id_for(base, size);
    cfg.explicit_keys.push_back("working_set");
    cfg.explicit_keys.push_back("experiment_id");

    try {
      validate(cfg);
    } catch (const Error& e) {
      if (e.code() == ErrorCode::Config && skip_over_budget &&
          std::string(e.what()).find("memory budget") != std::string::npos) {
        std::fprintf(stderr, "skipping %s: %s\n", human_bytes(size).c_str(), e.what());
        continue;
      }
      throw;
    }

    std::printf("\n=== %s: %s (%llu bytes)\n", std::string(cli_name(cfg.workload)).c_str(),
                human_bytes(size).c_str(), static_cast<unsigned long long>(size));
    RunOutcome outcome;
    internal::run_one(cfg, &outcome);
    completed.push_back(size);

    // One sweep row per experiment: the workload's primary metric.
    const std::string primary = (cfg.workload == Workload::PointerChase)
                                    ? "latency_ns_per_access"
                                    : "effective_bandwidth_gbps";
    std::vector<double> values;
    std::string unit;
    for (const auto& rec : outcome.records) {
      if (rec.phase != Phase::Measured || rec.thread_id != -1) continue;
      for (const auto& m : rec.metrics) {
        if (m.metric != primary) continue;
        values.push_back(m.value);
        unit = m.unit;
      }
    }
    if (values.empty()) continue;
    rows.push_back(SweepRow{outcome.experiment_id, std::string(cli_name(cfg.workload)), primary,
                            unit, size, cfg.stride_bytes, outcome.threads, Summary{}});
    row_values.push_back(std::move(values));
    out_dir = cfg.out_dir;
  }

  if (rows.empty()) {
    std::fprintf(stderr, "sweep produced no rows\n");
    return 1;
  }

  for (std::size_t i = 0; i < rows.size(); ++i) {
    rows[i].summary = summarize(std::move(row_values[i]));
  }

  write_sweep_summary((out_dir / "sweep-summary.csv").string(), rows);

  std::printf("\n%-12s %-22s %-6s %4s %14s %14s %14s %14s\n", "working set", "metric", "unit", "n",
              "median", "mean", "stdev", "max");
  for (const auto& r : rows) {
    std::printf("%-12s %-22s %-6s %4zu %14.6g %14.6g %14.6g %14.6g\n",
                human_bytes(r.working_set_bytes).c_str(), r.metric.c_str(), r.unit.c_str(),
                r.summary.n, r.summary.median, r.summary.mean, r.summary.stdev, r.summary.max);
  }
  std::printf("\nsweep summary written to %s\n", (out_dir / "sweep-summary.csv").string().c_str());
  return 0;
}

}  // namespace umb
