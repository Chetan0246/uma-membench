#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace umb {

/// Reads a small sysfs/proc file. Returns "" (never throws) when absent or
/// unreadable — several fields on this platform are root-only, and a benchmark
/// must degrade to "unknown" instead of failing discovery.
std::string read_small_file(const std::string& path);

struct CacheLevel {
  std::string level;              // "L1d" | "L1i" | "L2" | "L3"
  std::string type;               // "Data" | "Instruction" | "Unified"
  std::uint64_t size_bytes = 0;
  std::uint64_t coherency_line_bytes = 0;
  std::string shared_cpu_list;    // sysfs bitmap-ish list, e.g. "0-15"
  int instances = 0;              // distinct sysfs index dirs (16 => private per CPU)
};

struct CpuInfo {
  std::string vendor_id;
  std::string model_name;
  std::string family;   // /proc/cpuinfo "cpu family", kept as text: no assumptions
  std::string model;
  std::string stepping;
  std::vector<std::string> isa_flags;
  int logical_cpus = 0;
  int physical_cores = 0;
  int threads_per_core = 1;
  std::vector<CacheLevel> caches;

  // Frequency / power management, recorded because it perturbs measurements.
  std::string scaling_driver;
  std::string scaling_governor;
  std::string energy_performance_preference;
  std::string boost;
  std::string min_freq_khz;
  std::string max_freq_khz;          // scaling_min/max: the *policy* window
  std::string cpuinfo_min_freq_khz;  // hardware range, may be wider than the policy
  std::string cpuinfo_max_freq_khz;
  std::string microcode;
};

struct MemoryInfo {
  std::uint64_t total_bytes = 0;
  std::uint64_t available_bytes = 0;
  std::uint64_t swap_total_bytes = 0;
  std::string transparent_hugepage;  // "[madvise]" style sysfs line
  int numa_nodes = 0;
};

/// GPU memory partition as reported by the amdgpu sysfs driver. On this platform
/// the VRAM carveout / GTT split is itself a measurement input, so it is recorded
/// even for CPU-only experiments.
struct GpuSysfsCard {
  std::string card;  // "card1"
  std::string vendor_id;
  std::string device_id;
  std::uint64_t vram_total_bytes = 0;
  std::uint64_t vram_used_bytes = 0;
  std::uint64_t gtt_total_bytes = 0;
  std::uint64_t gtt_used_bytes = 0;
};

/// Runtime Vulkan capability probe. Populated by probe_gpu() (backend module);
/// every field is measured at runtime, none is compiled-in hardware knowledge.
struct GpuProbe {
  std::string api = "vulkan";
  bool loader_available = false;  // built with Vulkan AND loader resolved at runtime
  bool device_found = false;
  std::string reason;  // why not available; empty when device_found
  std::string device_name;
  std::string device_type;  // integrated_gpu | discrete_gpu | cpu | other
  std::string driver_name;
  std::string driver_info;
  std::string driver_version;  // numeric VkPhysicalDeviceProperties::driverVersion
  // Timestamp support (M5.1). `timestamp_period_ns` comes from
  // VkPhysicalDeviceLimits::timestampPeriod, `timestamp_valid_bits` from the compute
  // queue family. When valid bits are 0 the GPU cannot time a dispatch, and the backend
  // reports that instead of inventing a kernel time.
  bool timestamp_supported = false;
  float timestamp_period_ns = 0.0f;
  std::uint32_t timestamp_valid_bits = 0;
  // Memory path actually used for the measured buffer (M5.2), so a staged run can never be
  // mistaken for a zero-copy one.
  std::string memory_mode = "zero-copy";
  std::string memory_type_flags;   // e.g. "DEVICE_LOCAL|HOST_VISIBLE"
  std::uint32_t heap_index = 0;
  std::string api_version;
  std::uint32_t vendor_id = 0;
  std::uint32_t device_id = 0;
  int selected_index = -1;
  std::uint64_t heap_count = 0;
  std::uint64_t largest_heap_bytes = 0;
  /// True when some memory type is DEVICE_LOCAL|HOST_VISIBLE: the property that
  /// makes zero-copy UMA measurement possible through Vulkan.
  bool device_local_host_visible = false;
  /// Largest single heap that offers a DEVICE_LOCAL|HOST_VISIBLE type (not a sum:
  /// heaps would be double counted when several types alias the same heap).
  std::uint64_t device_local_host_visible_bytes = 0;
  std::vector<std::string> notes;
};

struct HardwareSnapshot {
  std::string hostname;
  std::string machine;  // uname -m
  std::string os_pretty_name;
  std::string kernel_release;
  std::string boot_id;
  std::string kernel_cmdline;
  std::string allowed_cpus;  // sched_getaffinity size
  CpuInfo cpu;
  MemoryInfo memory;
  std::vector<GpuSysfsCard> gpu_cards;
};

HardwareSnapshot discover_hardware();

}  // namespace umb
