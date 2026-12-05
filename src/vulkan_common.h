// Vulkan setup shared by the memory backend and the KV executor.
//
// Both need the same three things: pick a physical device with a compute queue, find a
// memory type with the right properties, and know whether the device can timestamp.
// Keeping one copy means a change (a new memory mode, a different ranking) lands once.

#pragma once

#if UMB_HAVE_VULKAN

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

namespace umb::vulkan_common {

/// A physical device chosen for compute, with the facts both callers need.
struct ComputeDevice {
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  std::uint32_t index = 0;          // index within vkEnumeratePhysicalDevices
  std::uint32_t queue_family = 0;   // first family with COMPUTE
  VkPhysicalDeviceProperties props{};
  std::uint32_t timestamp_valid_bits = 0;
  float timestamp_period_ns = 0.0f;
  std::uint32_t max_workgroups_x = 0;  // limits.maxComputeWorkGroupCount[0]
  bool timestamps_supported = false;
};

/// Picks a device. `requested_index >= 0` selects that index explicitly (and fails when it
/// does not exist or has no compute queue). Otherwise devices are ranked integrated GPU
/// first, then discrete, virtual, other, and CPU/software only when `allow_software`.
/// Returns false and fills `error` when no device qualifies.
bool pick_compute_device(VkInstance instance, int requested_index, bool allow_software,
                         ComputeDevice* out, std::string* error);

/// First memory type (restricted to `bits`) carrying all the `want` property flags.
/// Throws umb::Error{BackendUnavailable} when none matches.
std::uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& mem, std::uint32_t bits,
                               VkMemoryPropertyFlags want);

/// "DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT"-style string for a memory type, for metadata.
std::string memory_flags_string(const VkPhysicalDeviceMemoryProperties& mem, std::uint32_t type);

}  // namespace umb::vulkan_common

#endif  // UMB_HAVE_VULKAN
