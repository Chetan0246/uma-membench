#include "vulkan_common.h"

#if UMB_HAVE_VULKAN

#include <algorithm>
#include <string>
#include <vector>

#include "umembench/error.h"

namespace umb::vulkan_common {
namespace {

int rank_of(VkPhysicalDeviceType type, bool allow_software) {
  switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 0;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 1;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return allow_software ? 3 : -1;
    default: return allow_software ? 4 : -1;
  }
}

/// First queue family with a compute queue, or -1.
int compute_family_of(VkPhysicalDevice device, std::vector<VkQueueFamilyProperties>* families_out) {
  std::uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
  if (families_out != nullptr) *families_out = families;
  for (std::uint32_t f = 0; f < count; ++f) {
    if ((families[f].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) return static_cast<int>(f);
  }
  return -1;
}

void fill_from(VkPhysicalDevice device, std::uint32_t index, std::uint32_t family,
               const VkQueueFamilyProperties& queue, ComputeDevice* out) {
  out->physical = device;
  out->index = index;
  out->queue_family = family;
  vkGetPhysicalDeviceProperties(device, &out->props);
  out->timestamp_valid_bits = queue.timestampValidBits;
  out->timestamp_period_ns = out->props.limits.timestampPeriod;
  out->max_workgroups_x = out->props.limits.maxComputeWorkGroupCount[0];
  out->timestamps_supported =
      queue.timestampValidBits > 0 && out->props.limits.timestampPeriod > 0.0f;
}

}  // namespace

bool pick_compute_device(VkInstance instance, int requested_index, bool allow_software,
                         ComputeDevice* out, std::string* error) {
  std::uint32_t count = 0;
  VkResult result = vkEnumeratePhysicalDevices(instance, &count, nullptr);
  if (result != VK_SUCCESS) {
    *error = "vkEnumeratePhysicalDevices failed (VkResult " + std::to_string(result) + ")";
    return false;
  }
  if (count == 0) {
    *error = "Vulkan loader reported zero physical devices";
    return false;
  }
  std::vector<VkPhysicalDevice> devices(count);
  result = vkEnumeratePhysicalDevices(instance, &count, devices.data());
  if (result != VK_SUCCESS) {
    *error = "vkEnumeratePhysicalDevices(2) failed (VkResult " + std::to_string(result) + ")";
    return false;
  }

  if (requested_index >= 0) {
    if (requested_index >= static_cast<int>(count)) {
      *error = "--vulkan-device " + std::to_string(requested_index) +
               " does not exist (device count " + std::to_string(count) + ")";
      return false;
    }
    std::vector<VkQueueFamilyProperties> families;
    const int family = compute_family_of(devices[static_cast<std::size_t>(requested_index)], &families);
    if (family < 0) {
      *error = "requested device " + std::to_string(requested_index) +
               " has no COMPUTE queue family";
      return false;
    }
    fill_from(devices[static_cast<std::size_t>(requested_index)],
              static_cast<std::uint32_t>(requested_index), static_cast<std::uint32_t>(family),
              families[static_cast<std::size_t>(family)], out);
    return true;
  }

  int best_rank = 1 << 30;
  int best_index = -1;
  for (std::uint32_t i = 0; i < count; ++i) {
    std::vector<VkQueueFamilyProperties> families;
    const int family = compute_family_of(devices[i], &families);
    if (family < 0) continue;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(devices[i], &props);
    const int rank = rank_of(props.deviceType, allow_software);
    if (rank < 0) continue;
    if (rank < best_rank) {
      best_rank = rank;
      best_index = static_cast<int>(i);
      fill_from(devices[i], i, static_cast<std::uint32_t>(family),
                families[static_cast<std::size_t>(family)], out);
    }
  }
  if (best_index < 0) {
    *error =
        "no Vulkan physical device with a COMPUTE queue family matches the selection policy "
        "(integrated/discrete GPU preferred; software devices require allow_software_vulkan=true)";
    return false;
  }
  return true;
}

std::uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& mem, std::uint32_t bits,
                               VkMemoryPropertyFlags want) {
  for (std::uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) == 0) continue;
    if ((mem.memoryTypes[i].propertyFlags & want) == want) return i;
  }
  throw Error(ErrorCode::BackendUnavailable,
              "no Vulkan memory type satisfies the required property flags");
}

std::string memory_flags_string(const VkPhysicalDeviceMemoryProperties& mem, std::uint32_t type) {
  std::string flags;
  const VkMemoryPropertyFlags f = mem.memoryTypes[type].propertyFlags;
  if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) flags += "DEVICE_LOCAL|";
  if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) flags += "HOST_VISIBLE|";
  if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) flags += "HOST_COHERENT|";
  if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) flags += "HOST_CACHED|";
  if (!flags.empty()) flags.pop_back();
  return flags;
}

}  // namespace umb::vulkan_common

#endif  // UMB_HAVE_VULKAN
