#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace umb {

/// A point-in-time reading of the thermal / power / clock state.
///
/// Every field is optional: if a sensor does not exist or is not readable, the
/// value stays "unknown" (`has_* == false`, numbers left at 0, strings empty).
/// Nothing here is estimated or filled in from a table.
struct ThermalSample {
  std::string taken_utc;

  bool has_rapl = false;
  double package_energy_uj = 0.0;  // cumulative RAPL package counter
  std::string rapl_domain;         // e.g. "intel-rapl:0"

  bool has_cpu_temp = false;
  double cpu_temp_c = 0.0;
  std::string cpu_temp_source;  // e.g. "k10temp Tctl" / "thinkpad CPU"

  bool has_gpu_temp = false;
  double gpu_temp_c = 0.0;

  bool has_gpu_power = false;
  double gpu_power_uw = 0.0;

  bool has_cpu_freq = false;
  double cpu_freq_mhz = 0.0;  // policy0 (or the first readable policy)
  std::string cpu_freq_min_mhz_max_mhz;  // "1100..3301" observed limits

  bool has_gpu_clocks = false;
  double gpu_sclk_mhz = 0.0;
  double gpu_mclk_mhz = 0.0;
  bool has_gpu_busy = false;
  double gpu_busy_percent = 0.0;
};

ThermalSample sample_thermal();

/// Energy consumed between two samples, in joules. Handles a 32-bit RAPL wrap.
/// Returns -1 when either sample lacks the counter.
double energy_delta_joules(const ThermalSample& before, const ThermalSample& after);

/// One human-readable line per reading, used by --dry-run/--print-hardware and the
/// console report. Ends with a newline; empty when nothing was readable.
std::string describe_thermal(const ThermalSample& sample);

/// Polls CPU frequency (cpufreq policy0) and iGPU sclk at a fixed interval while a
/// measured window is open.
///
/// Why this exists: a single sample cannot distinguish "this stream got less
/// memory" from "this stream ran at a lower clock". On this platform a concurrent
/// CPU+GPU run can drop the CPU to its minimum frequency, and a throughput ratio
/// then reflects the clock, not interference. Sampling during the window makes that
/// difference measurable instead of arguable.
///
/// Cost: two sysfs reads per interval (~2 ms) — negligible, and it never touches the
/// benchmarked buffers.
class ClockSampler {
 public:
  struct Stats {
    int samples = 0;
    double cpu_freq_mean_mhz = 0.0;
    double cpu_freq_min_mhz = 0.0;
    double cpu_freq_max_mhz = 0.0;
    bool has_gpu = false;
    double gpu_sclk_mean_mhz = 0.0;
    double gpu_sclk_min_mhz = 0.0;
    double gpu_sclk_max_mhz = 0.0;
  };

  explicit ClockSampler(int interval_ms = 2);
  ~ClockSampler();

  ClockSampler(const ClockSampler&) = delete;
  ClockSampler& operator=(const ClockSampler&) = delete;

  void start();
  /// Stops sampling, joins the thread and returns the collected statistics.
  Stats stop();

 private:
  void loop();

  int interval_ms_;
  std::atomic<bool> stop_{false};
  bool started_ = false;
  std::thread thread_;
  std::mutex mutex_;
  std::vector<double> cpu_mhz_;
  std::vector<double> gpu_mhz_;
};

}  // namespace umb
