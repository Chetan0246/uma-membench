#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "umembench/affinity.h"
#include "umembench/types.h"

namespace umb {

/// Conservative default working set for a 16 GB machine: large enough to leave every
/// cache, small enough that a sweep cannot exhaust RAM.
constexpr std::uint64_t kDefaultWorkingSetBytes = 256ull << 20;
/// Hard policy cap on the memory a single run may ask for (data + copy + index).
constexpr std::uint64_t kDefaultMaxSizeBytes = 2ull << 30;
/// A run is refused when it would need more than this share of MemAvailable.
constexpr double kAvailableMemoryFraction = 0.75;

/// Everything a run needs. Every field here is echoed into metadata.json, so the
/// struct *is* the reproducibility record: no hidden global state in backends.
struct Config {
  // identity / output
  std::string name = "experiment";
  std::string experiment_id;  // empty => generated from timestamp + parameters
  std::string out_dir = "results";

  // execution
  Backend backend = Backend::Auto;
  Workload workload = Workload::StridedRead;
  Pattern pattern = Pattern::Stride;  // derived from `workload` by validate()
  std::uint64_t working_set_bytes = kDefaultWorkingSetBytes;
  std::uint64_t stride_bytes = 64;  // ignored by sequential_* (fixed at kAccessWidthBytes)
  int threads = 0;                  // 0 => all allowed CPUs
  int warmup = 3;
  int repetitions = 10;  // methodology floor is 10; smoke tests lower it explicitly
  std::uint64_t seed = 12345;
  /// Independent accumulators in read kernels (1 or 4). A single accumulator
  /// serialises the reduction, so at -O2 a read loop can end up issue-bound at ~1
  /// load/cycle and stop responding to cache residency. Recorded in metadata so the
  /// choice is never implicit; see docs/experiment_methodology.md.
  int accumulators = 4;
  /// Worker affinity. `None` keeps OS scheduling (backward compatible); `Physical` and
  /// `Compact` pin inside each worker before the warm-up barrier and are recorded.
  PinPolicy pin = PinPolicy::None;

  // safety limits
  std::uint64_t max_size_bytes = kDefaultMaxSizeBytes;  // policy cap per run

  // backend-specific
  int vulkan_device_index = -1;        // -1 => auto-select integrated GPU
  GpuMemoryMode gpu_memory = GpuMemoryMode::ZeroCopy;  // staged adds explicit H2D/D2H copies
  bool allow_software_vulkan = false;  // permit llvmpipe/lavapipe as a *control*

  // runner behaviour
  bool force = false;  // replace an existing experiment directory

  // bookkeeping
  std::vector<std::string> warnings;       // filled by validate()
  std::vector<std::string> explicit_keys;  // keys the user actually set

  /// Threads this run will actually use. 0 in the config means "all allowed CPUs".
  int effective_threads(int allowed_cpus) const;

  /// True when the user set this key (used to distinguish "default" from "chosen",
  /// so implied settings can be applied without pretending to override a choice).
  bool explicitly_set(std::string_view key) const;
};

Config default_config();

/// Rejects unusable combinations and normalises implied settings: pattern is derived
/// from the workload, and sequential_* workloads get their element stride. Throws
/// umb::Error{Config}, or records an explanation in `warnings`.
void validate(Config& cfg);

/// Bytes a run must be able to allocate: data (+ destination for copy, + the
/// permutation index for random workloads) plus a small fixed slack.
std::uint64_t required_memory_bytes(const Config& cfg);

/// Parses "64M", "64MiB", "4096", "1.5G". Binary multiples. Throws umb::Error{Config}.
std::uint64_t parse_size(std::string_view text, std::string_view what);

/// Applies a single `key = value` pair. Throws umb::Error{Config} on unknown key
/// or unparsable value, listing the valid keys.
void apply_kv(Config& cfg, std::string_view key, std::string_view value);

/// Line-oriented config: `key = value`, `#` or `;` comments, blank lines allowed.
void load_config_file(Config& cfg, const std::string& path);

/// Keys accepted by apply_kv(), in documentation order.
std::vector<std::string_view> valid_keys();

std::string human_bytes(std::uint64_t bytes);

/// Number of strided slots in a working set (working_set / stride).
std::uint64_t element_count(std::uint64_t working_set_bytes, std::uint64_t stride_bytes);

}  // namespace umb
