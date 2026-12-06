#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "umembench/config.h"
#include "umembench/error.h"
#include "umembench/kv.h"

namespace umb {

/// Optional KV primary stream (M6). When `enabled`, the primary stream is a KV
/// operation and the other stream is a plain sustained memory aggressor:
///   KV on the CPU -> the GPU runs the aggressor (plan.gpu: sequential|random-read)
///   KV on the GPU -> the CPU runs the aggressor (plan.cpu: sequential|random-read)
struct KvContention {
  bool enabled = false;
  kv::Spec spec;
  std::string profile_path;  // recorded, so the geometry can be reproduced exactly
};

/// Rendezvous point that releases the CPU and GPU streams into their *measured*
/// window together. Each stream calls `arrive_and_wait()` exactly once, from inside
/// its backend, after warm-up. The last arrival wakes everybody, so the residual
/// skew is (last arrival - first arrival) and is recorded per run.
class StartGate {
 public:
  explicit StartGate(int streams);

  /// Blocks until all streams arrived. Throws if the partner never arrives, so a
  /// failed stream can never deadlock the other one.
  void arrive_and_wait();

  /// Releases all waiters without waiting for the remaining streams (used when a
  /// stream failed before reaching the gate).
  void abort();

  /// Measured skew between the first arrival and the release, in microseconds.
  /// -1 when the gate never opened.
  double skew_us() const;
  int arrivals() const;
  bool aborted() const;

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  int total_ = 0;
  int arrived_ = 0;
  bool open_ = false;
  bool aborted_ = false;
  std::chrono::steady_clock::time_point first_arrival_{};
  double skew_us_ = -1.0;
};

/// One execution order entry: which condition, in which set.
struct ContentionPlan {
  Config cpu;  // backend is forced to Cpu
  Config gpu;  // backend is forced to Vulkan
  std::string out_dir = "results";
  std::string scenario;  // label used in ids and reports

  int cooldown_ms = 2000;  // rest between conditions (recorded, not a thermal proxy)
  int sets = 1;            // repeats of the whole condition set
  bool randomize_order = true;
  std::uint64_t order_seed = 7;
  bool force = false;
  bool include_gpu = true;  // false => CPU-only baseline only

  KvContention kv;  // empty unless --kv-op/kv_profile was given
};

/// Derived comparison of one concurrent condition against its baselines.
/// All values are unitless ratios except the throughputs (GB/s).
struct ContentionRatios {
  double cpu_baseline = 0.0;
  double cpu_concurrent = 0.0;
  double gpu_baseline = 0.0;
  double gpu_concurrent = 0.0;

  /// >= 1 means "slower than alone" for both throughput and latency metrics:
  /// throughput uses baseline/concurrent, latency uses concurrent/baseline.
  double cpu_slowdown = 0.0;
  double gpu_slowdown = 0.0;

  /// Sum of the two streams' *effective* rates while running together. This is not
  /// DRAM controller bandwidth and is never labelled as such.
  double combined_effective = 0.0;

  /// combined_effective / (cpu_baseline + gpu_baseline). 1.0 = no interference,
  /// < 1.0 = the streams interfere. Only defined when both baselines are throughput
  /// measurements; 0 when undefined.
  double interference_ratio = 0.0;

  bool cpu_metric_is_latency = false;
  bool defined = false;
};

ContentionRatios compute_ratios(double cpu_baseline, double cpu_concurrent, double gpu_baseline,
                                double gpu_concurrent, bool cpu_metric_is_latency);

/// Runs the condition set (cpu-only, gpu-only if available, concurrent), repeated
/// `sets` times in a randomised order, writing one experiment directory per
/// condition plus `contention.json` and the two CSV summaries. Returns 0 on success.
int run_contention(const ContentionPlan& plan);

/// Execution order for one set. Exposed so the randomisation is unit-testable
/// (same seed => same order) without running any experiment.
std::vector<std::string> contention_order(const std::vector<std::string>& modes, bool randomize,
                                          std::uint64_t seed, int set_index);

/// Contention-specific config file: `key = value`, with both streams described.
void load_contention_config(ContentionPlan& plan, const std::string& path);

/// Applies one contention key (the same keys the config file accepts). Throws
/// umb::Error{Config} on unknown keys, listing the valid ones.
void apply_contention_kv(ContentionPlan& plan, const std::string& key, const std::string& value);

/// Normalises (backend pins, stride rules) and validates both stream configs plus
/// the plan-level fields. Throws umb::Error{Config}/{Usage}.
void validate_contention_plan(ContentionPlan& plan);

/// First-order clock decomposition used by every contention report: the slowdown a
/// stream's own clock change explains, and what is left unexplained.
struct ClockDecomposition {
  double clock_ratio = 0.0;           // concurrent / baseline
  double expected_slowdown = 0.0;     // 1 / clock_ratio
  double unexplained_slowdown = 0.0;  // observed / expected
};
ClockDecomposition decompose_slowdown(double observed_slowdown, double baseline_clock_mhz,
                                      double concurrent_clock_mhz);

/// Wraps a failed KV primary stream for the contention driver. Exists so the error code
/// travels with the message: a verification failure must still exit 5 (fail-before-write).
Error kv_stream_failure(const std::string& detail, ErrorCode code);

std::string describe_contention_plan(const ContentionPlan& plan);

/// The metric that represents a stream in the ratio computation.
const char* primary_metric(Workload workload, Backend backend);

}  // namespace umb
