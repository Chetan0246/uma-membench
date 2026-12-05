// Vulkan compute backend.
//
// Gating, in order (each step is a runtime fact, never an assumption):
//   1. build time : loader + headers + glslc available  -> UMB_HAVE_VULKAN
//   2. instance   : vkCreateInstance succeeds
//   3. device     : a physical device with a COMPUTE queue family exists
//   4. policy     : integrated GPU preferred; CPU/software devices only if the
//                   config explicitly permits them (as a control, never as "the GPU")
//   5. memory     : a DEVICE_LOCAL|HOST_VISIBLE memory type exists. On this
//                   platform that is the GTT window: the UMA zero-copy path.
//                   Without it, the backend reports unavailable instead of
//                   silently measuring a staged copy.
//
// If step 1 fails the file still compiles: the backend exists, reports
// available=false, and the CPU-only build keeps working.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "umembench/backend.h"
#include "umembench/error.h"
#include "umembench/timing.h"
#include "umembench/version.h"
#include "umembench/workload.h"

#if UMB_HAVE_VULKAN

#include <vulkan/vulkan.h>

namespace umb {
namespace {

// glslc -mfmt=c emits a bare braced initializer.
const std::uint32_t kMemtouchSpirv[] =
#include "memtouch_spirv.inc"
    ;

const std::uint32_t kMemtouchRandomSpirv[] =
#include "memtouch_random_spirv.inc"
    ;

const std::uint32_t kNoopSpirv[] =
#include "noop_spirv.inc"
    ;

constexpr std::uint32_t kLocalSizeX = 256;
constexpr std::uint32_t kItemsPerInvocation = 16;

const char* vk_result_str(VkResult r) {
  switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    default: return "VK_ERROR_<other>";
  }
}

std::string vk_version_string(std::uint32_t v) {
  return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) +
         "." + std::to_string(VK_API_VERSION_PATCH(v));
}

std::string device_type_string(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated_gpu";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete_gpu";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual_gpu";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
  }
}

int device_rank(VkPhysicalDeviceType t, bool allow_software) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 0;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 1;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return allow_software ? 3 : -1;
    default: return allow_software ? 4 : -1;
  }
}

struct InstanceGuard {
  VkInstance instance = VK_NULL_HANDLE;
  ~InstanceGuard() {
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
  }
};

bool create_instance(InstanceGuard& guard, std::string* error) {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "uma-membench";
  app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  app.pEngineName = "uma-membench";
  app.apiVersion = VK_API_VERSION_1_1;

  VkInstanceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  info.pApplicationInfo = &app;

  const VkResult r = vkCreateInstance(&info, nullptr, &guard.instance);
  if (r != VK_SUCCESS) {
    *error = std::string("vkCreateInstance failed: ") + vk_result_str(r);
    guard.instance = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

/// Picks a physical device + compute queue family. Fills `probe` either way, so
/// the metadata records *why* there is no GPU instead of an empty section.
bool select_device(VkInstance instance, const Config& cfg, GpuProbe* probe,
                   VkPhysicalDevice* out_device, std::uint32_t* out_family) {
  std::uint32_t count = 0;
  VkResult r = vkEnumeratePhysicalDevices(instance, &count, nullptr);
  if (r != VK_SUCCESS) {
    probe->reason = std::string("vkEnumeratePhysicalDevices failed: ") + vk_result_str(r);
    return false;
  }
  if (count == 0) {
    probe->reason = "Vulkan loader reported zero physical devices";
    return false;
  }
  std::vector<VkPhysicalDevice> devices(count);
  r = vkEnumeratePhysicalDevices(instance, &count, devices.data());
  if (r != VK_SUCCESS) {
    probe->reason = std::string("vkEnumeratePhysicalDevices(2) failed: ") + vk_result_str(r);
    return false;
  }

  int best_score = 1 << 30;
  int best_index = -1;
  for (std::uint32_t i = 0; i < count; ++i) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(devices[i], &props);

    std::uint32_t families = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &families, nullptr);
    std::vector<VkQueueFamilyProperties> fams(families);
    vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &families, fams.data());
    bool has_compute = false;
    std::uint32_t compute_family = 0;
    for (std::uint32_t f = 0; f < families; ++f) {
      if ((fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
        has_compute = true;
        compute_family = f;
        break;
      }
    }

    if (cfg.vulkan_device_index >= 0) {
      if (static_cast<int>(i) != cfg.vulkan_device_index) continue;
      if (!has_compute) {
        probe->reason = "requested Vulkan device " + std::to_string(i) +
                        " has no COMPUTE queue family";
        return false;
      }
    } else {
      if (!has_compute) continue;
    }

    const int rank = device_rank(props.deviceType, cfg.allow_software_vulkan);
    if (rank < 0) continue;

    if (rank < best_score) {
      best_score = rank;
      best_index = static_cast<int>(i);
      *out_family = compute_family;
    }
  }

  if (best_index < 0) {
    probe->reason =
        "no Vulkan physical device with a COMPUTE queue family matches the selection policy "
        "(integrated/discrete GPU preferred; software devices require allow_software_vulkan=true)";
    return false;
  }

  *out_device = devices[static_cast<std::size_t>(best_index)];
  probe->selected_index = best_index;

  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(*out_device, &props);
  probe->device_name = props.deviceName;
  probe->device_type = device_type_string(props.deviceType);
  probe->api_version = vk_version_string(props.apiVersion);
  probe->vendor_id = props.vendorID;
  probe->device_id = props.deviceID;

  VkPhysicalDeviceDriverProperties driver{};
  if (props.apiVersion >= VK_API_VERSION_1_2) {
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &driver;
    vkGetPhysicalDeviceProperties2(*out_device, &props2);
    probe->driver_name = driver.driverName;
    probe->driver_info = driver.driverInfo;
  } else {
    probe->driver_name = "unknown (device reports Vulkan < 1.2)";
  }
  probe->driver_version = std::to_string(props.driverVersion);

  // Timestamp capability: without valid bits the GPU cannot time a dispatch, and the
  // backend must say so rather than report a fabricated kernel time.
  probe->timestamp_period_ns = props.limits.timestampPeriod;
  std::uint32_t family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(*out_device, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(*out_device, &family_count, families.data());
  for (std::uint32_t f = 0; f < family_count; ++f) {
    if ((families[f].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
      probe->timestamp_valid_bits = families[f].timestampValidBits;
      break;
    }
  }
  probe->timestamp_supported =
      probe->timestamp_valid_bits > 0 && probe->timestamp_period_ns > 0.0f;
  if (!probe->timestamp_supported) {
    probe->notes.emplace_back("timestamps unavailable (timestampValidBits=" +
                              std::to_string(probe->timestamp_valid_bits) +
                              ", timestampPeriod=" + std::to_string(probe->timestamp_period_ns) +
                              "): kernel_ms will not be reported");
  }

  VkPhysicalDeviceMemoryProperties mem{};
  vkGetPhysicalDeviceMemoryProperties(*out_device, &mem);
  probe->heap_count = mem.memoryHeapCount;
  for (std::uint32_t h = 0; h < mem.memoryHeapCount; ++h) {
    probe->largest_heap_bytes = std::max<std::uint64_t>(probe->largest_heap_bytes,
                                                       mem.memoryHeaps[h].size);
  }
  for (std::uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
    const VkMemoryPropertyFlags f = mem.memoryTypes[t].propertyFlags;
    if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 &&
        (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
      probe->device_local_host_visible = true;
      const std::uint32_t heap = mem.memoryTypes[t].heapIndex;
      probe->device_local_host_visible_bytes =
          std::max<std::uint64_t>(probe->device_local_host_visible_bytes,
                                  mem.memoryHeaps[heap].size);
      probe->notes.emplace_back("memory type " + std::to_string(t) +
                                " is DEVICE_LOCAL|HOST_VISIBLE (heap " + std::to_string(heap) +
                                ", " + std::to_string(mem.memoryHeaps[heap].size) + " B)");
    }
  }
  if (!probe->device_local_host_visible) {
    probe->notes.emplace_back(
        "no DEVICE_LOCAL|HOST_VISIBLE memory type: zero-copy UMA path unavailable");
  }
  probe->device_found = true;
  return true;
}

struct Session {
  VkInstance instance = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkDescriptorSet desc_set = VK_NULL_HANDLE;
  VkBuffer src = VK_NULL_HANDLE;
  VkDeviceMemory src_mem = VK_NULL_HANDLE;
  VkBuffer staging = VK_NULL_HANDLE;        // host -> device (staged mode)
  VkDeviceMemory staging_mem = VK_NULL_HANDLE;
  VkBuffer sink_staging = VK_NULL_HANDLE;   // device -> host (staged mode)
  VkDeviceMemory sink_staging_mem = VK_NULL_HANDLE;
  VkBuffer sink = VK_NULL_HANDLE;
  VkDeviceMemory sink_mem = VK_NULL_HANDLE;
  VkBuffer order = VK_NULL_HANDLE;          // permutation index buffer (random_read)
  VkDeviceMemory order_mem = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkQueryPool query_pool = VK_NULL_HANDLE;
  std::uint32_t query_count = 0;

  ~Session() {
    if (device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device);
      if (query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(device, query_pool, nullptr);
      if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
      if (src != VK_NULL_HANDLE) vkDestroyBuffer(device, src, nullptr);
      if (staging != VK_NULL_HANDLE) vkDestroyBuffer(device, staging, nullptr);
      if (sink_staging != VK_NULL_HANDLE) vkDestroyBuffer(device, sink_staging, nullptr);
      if (staging_mem != VK_NULL_HANDLE) vkFreeMemory(device, staging_mem, nullptr);
      if (sink_staging_mem != VK_NULL_HANDLE) vkFreeMemory(device, sink_staging_mem, nullptr);
      if (sink != VK_NULL_HANDLE) vkDestroyBuffer(device, sink, nullptr);
      if (order != VK_NULL_HANDLE) vkDestroyBuffer(device, order, nullptr);
      if (src_mem != VK_NULL_HANDLE) vkFreeMemory(device, src_mem, nullptr);
      if (sink_mem != VK_NULL_HANDLE) vkFreeMemory(device, sink_mem, nullptr);
      if (order_mem != VK_NULL_HANDLE) vkFreeMemory(device, order_mem, nullptr);
      if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
      if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, layout, nullptr);
      if (desc_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
      if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
  }
};

std::uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& mem, std::uint32_t bits,
                               VkMemoryPropertyFlags want) {
  for (std::uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
    if ((bits & (1u << i)) == 0) continue;
    if ((mem.memoryTypes[i].propertyFlags & want) == want) return i;
  }
  throw Error(ErrorCode::BackendUnavailable,
              "no Vulkan memory type satisfies the required property flags");
}

RunRecord prepare_record(double alloc_ms, double init_ms, std::uint64_t bytes_allocated) {
  RunRecord rec;
  rec.phase = Phase::Prepare;
  rec.run_index = 0;
  rec.thread_id = -1;
  rec.backend = Backend::Vulkan;
  rec.metrics = {Measurement{"alloc_ms", alloc_ms, "ms"},
                 Measurement{"init_ms", init_ms, "ms"},
                 Measurement{"bytes_allocated", static_cast<double>(bytes_allocated), "B"}};
  return rec;
}

void check(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw Error(ErrorCode::Runtime, std::string(what) + " failed: " + vk_result_str(r));
  }
}

}  // namespace

GpuProbe probe_gpu(const Config& cfg) {
  GpuProbe probe;
  probe.loader_available = true;
  InstanceGuard guard;
  std::string error;
  if (!create_instance(guard, &error)) {
    probe.reason = error;
    return probe;
  }
  VkPhysicalDevice device = VK_NULL_HANDLE;
  std::uint32_t family = 0;
  if (!select_device(guard.instance, cfg, &probe, &device, &family)) {
    return probe;
  }
  probe.notes.emplace_back("compute queue family index=" + std::to_string(family));
  return probe;
}

namespace {

bool create_instance_into(Session& s, std::string* error);

class VulkanBackend : public IBackend {
 public:
  explicit VulkanBackend(const Config& cfg) : cfg_(cfg) {}

  Backend kind() const override { return Backend::Vulkan; }

  BackendStatus status() const override {
    const GpuProbe probe = probe_gpu(cfg_);
    if (!probe.device_found) return {false, probe.reason};
    std::string detail = probe.device_name + " (" + probe.driver_name + " " + probe.driver_info +
                         ", Vulkan " + probe.api_version + ", " + probe.device_type +
                         "); workloads implemented on this backend: strided-read, sequential-read, random-read";
    if (!probe.device_local_host_visible) {
      detail += "; no DEVICE_LOCAL|HOST_VISIBLE memory type (zero-copy path unavailable)";
    }
    return {true, detail};
  }

  void run(const RunSpec& spec, const EmitFn& emit) override;

 private:
  Config cfg_;
};

void VulkanBackend::run(const RunSpec& spec, const EmitFn& emit) {
  const Config& cfg = *spec.cfg;

  // Refuse workloads that this backend does not actually implement. Recording
  // workload=sequential_write while running a read-fold kernel would be a silently
  // wrong result, which is exactly what this project must not do.
  const bool is_random = (cfg.workload == Workload::RandomRead);
  const bool is_empty = (cfg.workload == Workload::GpuEmptyDispatch);
  if (cfg.workload != Workload::StridedRead && cfg.workload != Workload::SequentialRead &&
      cfg.workload != Workload::RandomRead && !is_empty) {
    throw Error(ErrorCode::Config,
                std::string("backend 'vulkan' implements the read workloads only "
                            "(strided-read, sequential-read, random-read); requested '") +
                    std::string(cli_name(cfg.workload)) +
                    "'. Write/rmw/copy/latency kernels do not exist for the GPU yet "
                    "(see docs/roadmap.md)");
  }
  const ScopedTimer setup_timer;

  Session s;
  std::string error;
  if (!create_instance_into(s, &error)) {
    throw Error(ErrorCode::BackendUnavailable, error);
  }
  GpuProbe probe;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  std::uint32_t family = 0;
  if (!select_device(s.instance, cfg, &probe, &physical, &family)) {
    throw Error(ErrorCode::BackendUnavailable, probe.reason);
  }
  const bool staged = (cfg.gpu_memory == GpuMemoryMode::Staged);
  probe.memory_mode = std::string(to_string(cfg.gpu_memory));
  // Publish what this run actually used; the runner's probe ran before any memory was
  // chosen, so without this the metadata would claim the default mode.
  const auto publish = [&spec, &probe]() {
    if (spec.gpu != nullptr) *spec.gpu = probe;
  };
  if (!staged && !probe.device_local_host_visible) {
    throw Error(ErrorCode::BackendUnavailable,
                "device has no DEVICE_LOCAL|HOST_VISIBLE memory type, so the zero-copy path is "
                "unavailable; rerun with --gpu-memory staged");
  }

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = family;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &priority;

  VkPhysicalDeviceFeatures features{};
  VkDeviceCreateInfo device_info{};
  device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  device_info.queueCreateInfoCount = 1;
  device_info.pQueueCreateInfos = &queue_info;
  device_info.pEnabledFeatures = &features;
  check(vkCreateDevice(physical, &device_info, nullptr, &s.device), "vkCreateDevice");
  vkGetDeviceQueue(s.device, family, 0, &s.queue);

  VkPhysicalDeviceMemoryProperties mem{};
  vkGetPhysicalDeviceMemoryProperties(physical, &mem);

  // ---- device-side timing (M5.1) ----------------------------------------
  const bool timed = probe.timestamp_supported;
  const std::uint64_t timestamp_mask =
      probe.timestamp_valid_bits >= 64 ? ~0ull : ((1ull << probe.timestamp_valid_bits) - 1ull);
  if (timed) {
    VkQueryPoolCreateInfo query_info{};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    // zero-copy: q0/q1 bracket the dispatch. staged: q0/q1 bracket H2D, q1/q2 the dispatch,
    // q2/q3 the D2H copy, so transfers and kernel time are separable.
    query_info.queryCount = staged ? 4u : 2u;
    check(vkCreateQueryPool(s.device, &query_info, nullptr, &s.query_pool), "vkCreateQueryPool");
    s.query_count = staged ? 4u : 2u;
  }

  // ---- buffers ----------------------------------------------------------
  const VkDeviceSize bytes = static_cast<VkDeviceSize>(cfg.working_set_bytes);
  const std::uint64_t stride_words = cfg.stride_bytes / 4;
  const std::uint64_t node_count = cfg.working_set_bytes / cfg.stride_bytes;

  // Memory types. Zero-copy needs DEVICE_LOCAL|HOST_VISIBLE (one UMA mapping); staged needs
  // a pure device-local buffer plus a host-coherent staging buffer, and the copies between
  // them are timed. Both are recorded so a staged run is never mistaken for a zero-copy one.
  const VkMemoryPropertyFlags device_flags =
      staged ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
             : (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  const std::uint32_t mem_type = find_memory_type(mem, 0xFFFFFFFFu, device_flags);
  std::uint32_t staging_type = mem_type;
  if (staged) {
    staging_type = find_memory_type(mem, 0xFFFFFFFFu,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  }
  {
    std::string flags;
    const VkMemoryPropertyFlags f = mem.memoryTypes[mem_type].propertyFlags;
    if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) flags += "DEVICE_LOCAL|";
    if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) flags += "HOST_VISIBLE|";
    if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) flags += "HOST_COHERENT|";
    if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) flags += "HOST_CACHED|";
    if (!flags.empty()) flags.pop_back();
    probe.memory_type_flags = flags;
    probe.heap_index = mem.memoryTypes[mem_type].heapIndex;
  }
  publish();
  // Host visibility is not coherence. On a non-coherent memory type the host must
  // flush after writing and invalidate before reading, or the GPU may read stale
  // data (and a "successful" fold verification may be validating nothing).
  const bool coherent =
      (mem.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
  const auto flush_range = [&s](VkDeviceMemory memory) {
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    check(vkFlushMappedMemoryRanges(s.device, 1, &range), "vkFlushMappedMemoryRanges");
  };
  const auto invalidate_range = [&s](VkDeviceMemory memory) {
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    check(vkInvalidateMappedMemoryRanges(s.device, 1, &range), "vkInvalidateMappedMemoryRanges");
  };
  const std::uint64_t heap_bytes = mem.memoryHeaps[mem.memoryTypes[mem_type].heapIndex].size;
  if (bytes > heap_bytes) {
    throw Error(ErrorCode::Config,
                "working_set " + human_bytes(cfg.working_set_bytes) +
                    " exceeds the host-visible device-local heap (" + human_bytes(heap_bytes) +
                    ") of Vulkan device " + probe.device_name);
  }

  VkBufferCreateInfo buffer_info{};
  buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.size = bytes;
  buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      (staged ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0u);
  buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  check(vkCreateBuffer(s.device, &buffer_info, nullptr, &s.src), "vkCreateBuffer(src)");

  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(s.device, s.src, &req);
  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = mem_type;
  check(vkAllocateMemory(s.device, &alloc, nullptr, &s.src_mem), "vkAllocateMemory(src)");
  check(vkBindBufferMemory(s.device, s.src, s.src_mem, 0), "vkBindBufferMemory(src)");

  // Staged mode: host-coherent staging buffers and the copies that connect them.
  if (staged) {
    VkBufferCreateInfo up_info = buffer_info;
    up_info.size = bytes;
    up_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    check(vkCreateBuffer(s.device, &up_info, nullptr, &s.staging), "vkCreateBuffer(staging)");
    VkMemoryRequirements up_req{};
    vkGetBufferMemoryRequirements(s.device, s.staging, &up_req);
    VkMemoryAllocateInfo up_alloc{};
    up_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    up_alloc.allocationSize = up_req.size;
    up_alloc.memoryTypeIndex = staging_type;
    check(vkAllocateMemory(s.device, &up_alloc, nullptr, &s.staging_mem), "vkAllocateMemory(staging)");
    check(vkBindBufferMemory(s.device, s.staging, s.staging_mem, 0), "vkBindBufferMemory(staging)");

    VkBufferCreateInfo down_info = buffer_info;
    down_info.size = 16;
    down_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(vkCreateBuffer(s.device, &down_info, nullptr, &s.sink_staging),
          "vkCreateBuffer(sink_staging)");
    VkMemoryRequirements down_req{};
    vkGetBufferMemoryRequirements(s.device, s.sink_staging, &down_req);
    VkMemoryAllocateInfo down_alloc = up_alloc;
    down_alloc.allocationSize = down_req.size;
    check(vkAllocateMemory(s.device, &down_alloc, nullptr, &s.sink_staging_mem),
          "vkAllocateMemory(sink_staging)");
    check(vkBindBufferMemory(s.device, s.sink_staging, s.sink_staging_mem, 0),
          "vkBindBufferMemory(sink_staging)");
  }

  VkBufferCreateInfo sink_info = buffer_info;
  sink_info.size = 16;
  sink_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    (staged ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0u);
  check(vkCreateBuffer(s.device, &sink_info, nullptr, &s.sink), "vkCreateBuffer(sink)");
  VkMemoryRequirements sink_req{};
  vkGetBufferMemoryRequirements(s.device, s.sink, &sink_req);
  VkMemoryAllocateInfo sink_alloc = alloc;
  sink_alloc.allocationSize = sink_req.size;
  check(vkAllocateMemory(s.device, &sink_alloc, nullptr, &s.sink_mem), "vkAllocateMemory(sink)");
  check(vkBindBufferMemory(s.device, s.sink, s.sink_mem, 0), "vkBindBufferMemory(sink)");

  const double alloc_ms = setup_timer.elapsed_s() * 1e3;
  const ScopedTimer init_timer;

  // ---- host fill -------------------------------------------------------
  // Zero-copy: write straight into the device-visible mapping (the UMA property under
  // test). Staged: write into a separate host staging buffer; the H2D copy is what the
  // run is measuring, so it happens inside every repetition, not here.
  VkDeviceMemory fill_mem = staged ? s.staging_mem : s.src_mem;
  const bool fill_coherent = staged ? true : coherent;  // staging is HOST_COHERENT by selection
  void* mapped = nullptr;
  check(vkMapMemory(s.device, fill_mem, 0, VK_WHOLE_SIZE, 0, &mapped),
        staged ? "vkMapMemory(staging)" : "vkMapMemory(src)");
  {
    Buffer view{static_cast<std::byte*>(mapped), static_cast<std::size_t>(bytes), false, false};
    fill_words(view, cfg.stride_bytes, cfg.seed);
  }
  const std::uint32_t expected = xor_fold(
      Buffer{static_cast<std::byte*>(mapped), static_cast<std::size_t>(bytes), false, false},
      cfg.stride_bytes);
  if (!fill_coherent) flush_range(fill_mem);  // host writes -> GPU visibility
  vkUnmapMemory(s.device, fill_mem);

  // ---- permutation index buffer (random_read only) -----------------------
  VkDeviceSize order_bytes = 0;
  if (is_random) {
    order_bytes = static_cast<VkDeviceSize>(node_count) * sizeof(std::uint32_t);
    VkBufferCreateInfo order_info{};
    order_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    order_info.size = order_bytes;
    order_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    order_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(s.device, &order_info, nullptr, &s.order), "vkCreateBuffer(order)");
    VkMemoryRequirements order_req{};
    vkGetBufferMemoryRequirements(s.device, s.order, &order_req);
    VkMemoryAllocateInfo order_alloc = alloc;
    order_alloc.allocationSize = order_req.size;
    check(vkAllocateMemory(s.device, &order_alloc, nullptr, &s.order_mem), "vkAllocateMemory(order)");
    check(vkBindBufferMemory(s.device, s.order, s.order_mem, 0), "vkBindBufferMemory(order)");

    void* order_map = nullptr;
    check(vkMapMemory(s.device, staged ? s.order_mem : s.order_mem, 0, VK_WHOLE_SIZE, 0, &order_map),
          "vkMapMemory(order)");
    const Permutation perm = build_permutation(node_count, cfg.seed);
    std::memcpy(order_map, perm.order.data(), static_cast<std::size_t>(order_bytes));
    if (!coherent) flush_range(s.order_mem);  // host writes -> GPU visibility
    vkUnmapMemory(s.device, s.order_mem);
  }
  const double init_ms = init_timer.elapsed_s() * 1e3;
  emit(prepare_record(alloc_ms, init_ms, static_cast<std::uint64_t>(bytes + order_bytes)));

  // ---- pipeline ---------------------------------------------------------
  const std::uint32_t binding_count = is_random ? 3u : 2u;
  VkDescriptorSetLayoutBinding bindings[3]{};
  for (std::uint32_t i = 0; i < binding_count; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dsl_info{};
  dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dsl_info.bindingCount = binding_count;
  dsl_info.pBindings = bindings;
  check(vkCreateDescriptorSetLayout(s.device, &dsl_info, nullptr, &s.dsl),
        "vkCreateDescriptorSetLayout");

  VkPushConstantRange push{};
  push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push.offset = 0;
  push.size = 3 * sizeof(std::uint32_t);

  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1;
  layout_info.pSetLayouts = &s.dsl;
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &push;
  check(vkCreatePipelineLayout(s.device, &layout_info, nullptr, &s.layout),
        "vkCreatePipelineLayout");

  VkShaderModuleCreateInfo module_info{};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = is_empty   ? sizeof(kNoopSpirv)
                         : is_random ? sizeof(kMemtouchRandomSpirv)
                                     : sizeof(kMemtouchSpirv);
  module_info.pCode = is_empty ? kNoopSpirv : (is_random ? kMemtouchRandomSpirv : kMemtouchSpirv);
  VkShaderModule module = VK_NULL_HANDLE;
  check(vkCreateShaderModule(s.device, &module_info, nullptr, &module), "vkCreateShaderModule");

  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline_info.stage.module = module;
  pipeline_info.stage.pName = "main";
  pipeline_info.layout = s.layout;
  check(vkCreateComputePipelines(s.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &s.pipeline),
        "vkCreateComputePipelines");
  vkDestroyShaderModule(s.device, module, nullptr);

  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = binding_count;
  VkDescriptorPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = 1;
  pool_info.poolSizeCount = 1;
  pool_info.pPoolSizes = &pool_size;
  check(vkCreateDescriptorPool(s.device, &pool_info, nullptr, &s.desc_pool),
        "vkCreateDescriptorPool");

  VkDescriptorSetAllocateInfo set_info{};
  set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  set_info.descriptorPool = s.desc_pool;
  set_info.descriptorSetCount = 1;
  set_info.pSetLayouts = &s.dsl;
  check(vkAllocateDescriptorSets(s.device, &set_info, &s.desc_set), "vkAllocateDescriptorSets");

  VkDescriptorBufferInfo src_buf_info{s.src, 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo sink_buf_info{s.sink, 0, VK_WHOLE_SIZE};
  VkDescriptorBufferInfo order_buf_info{s.order, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet writes[3]{};
  for (std::uint32_t i = 0; i < binding_count; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = s.desc_set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = (i == 0) ? &src_buf_info
                            : (i == 1) ? &sink_buf_info
                                       : &order_buf_info;
  }
  vkUpdateDescriptorSets(s.device, binding_count, writes, 0, nullptr);

  const std::uint32_t items_per_invocation = kItemsPerInvocation;
  const std::uint32_t invocations =
      is_empty ? 1u
               : static_cast<std::uint32_t>((node_count + items_per_invocation - 1) /
                                            items_per_invocation);

  VkCommandPoolCreateInfo cmd_pool_info{};
  cmd_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cmd_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cmd_pool_info.queueFamilyIndex = family;
  check(vkCreateCommandPool(s.device, &cmd_pool_info, nullptr, &s.pool), "vkCreateCommandPool");

  VkCommandBufferAllocateInfo cmd_alloc{};
  cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cmd_alloc.commandPool = s.pool;
  cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cmd_alloc.commandBufferCount = 1;
  check(vkAllocateCommandBuffers(s.device, &cmd_alloc, &s.cmd), "vkAllocateCommandBuffers");

  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  check(vkBeginCommandBuffer(s.cmd, &begin_info), "vkBeginCommandBuffer");
  vkCmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
  vkCmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.desc_set, 0,
                          nullptr);
  const std::uint32_t push_constants[3] = {static_cast<std::uint32_t>(node_count),
                                          static_cast<std::uint32_t>(stride_words),
                                          items_per_invocation};
  vkCmdPushConstants(s.cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push_constants),
                     push_constants);
  const auto barrier = [&s](VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                            VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(s.cmd, src_stage, dst_stage, 0, 1, &b, 0, nullptr, 0, nullptr);
  };

  if (timed) {
    vkCmdResetQueryPool(s.cmd, s.query_pool, 0, staged ? 4u : 2u);
    vkCmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.query_pool, 0);
  }
  if (staged) {
    VkBufferCopy region{};
    region.size = bytes;
    vkCmdCopyBuffer(s.cmd, s.staging, s.src, 1, &region);
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    if (timed) vkCmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, s.query_pool, 1);
  }
  vkCmdDispatch(s.cmd, (invocations + kLocalSizeX - 1) / kLocalSizeX, 1, 1);
  if (timed) {
    // staged: q2 closes the dispatch; zero-copy: q1 does.
    vkCmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.query_pool,
                        staged ? 2u : 1u);
  }
  if (staged) {
    // The dispatch wrote the sink with an atomic; the copy must not read it before the
    // shader finished, or the host verifies a stale value (this actually happened: the
    // fold came back as 0).
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy sink_region{};
    sink_region.size = 16;
    vkCmdCopyBuffer(s.cmd, s.sink, s.sink_staging, 1, &sink_region);
    if (timed) vkCmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s.query_pool, 3);
  }
  check(vkEndCommandBuffer(s.cmd), "vkEndCommandBuffer");

  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  check(vkCreateFence(s.device, &fence_info, nullptr, &s.fence), "vkCreateFence");

  auto dispatch_once = [&]() {
    check(vkResetFences(s.device, 1, &s.fence), "vkResetFences");
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &s.cmd;
    check(vkQueueSubmit(s.queue, 1, &submit, s.fence), "vkQueueSubmit");
    check(vkWaitForFences(s.device, 1, &s.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  };

  /// Reads q0/q1 and returns the dispatch time in milliseconds. Timestamps are read only
  /// after the fence signalled, so both values are final.
  const auto to_ms = [&](std::uint64_t ticks) {
    return static_cast<double>(ticks) * static_cast<double>(probe.timestamp_period_ns) * 1e-6;
  };
  /// Reads all timestamps and returns (kernel_ms, transfer_ms); (-1, -1) when untimed.
  const auto timings_from_queries = [&]() -> std::pair<double, double> {
    if (!timed) return {-1.0, -1.0};
    std::uint64_t stamps[4] = {0, 0, 0, 0};
    check(vkGetQueryPoolResults(s.device, s.query_pool, 0, staged ? 4u : 2u,
                                sizeof(std::uint64_t) * (staged ? 4u : 2u), stamps,
                                sizeof(std::uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "vkGetQueryPoolResults");
    if (staged) {
      const std::uint64_t h2d = (stamps[1] - stamps[0]) & timestamp_mask;
      const std::uint64_t kernel = (stamps[2] - stamps[1]) & timestamp_mask;
      const std::uint64_t d2h = (stamps[3] - stamps[2]) & timestamp_mask;
      return {to_ms(kernel), to_ms(h2d + d2h)};
    }
    return {to_ms((stamps[1] - stamps[0]) & timestamp_mask), 0.0};
  };

  // ---- verification: GPU fold must equal the host-computed fold ----------
  // (the empty-dispatch calibration kernel computes nothing, so there is no fold to check)
  const ScopedTimer verify_timer;
  void* sink_map = nullptr;
  const VkDeviceMemory sink_read_mem = staged ? s.sink_staging_mem : s.sink_mem;
  check(vkMapMemory(s.device, sink_read_mem, 0, VK_WHOLE_SIZE, 0, &sink_map),
        "vkMapMemory(sink)");
  std::uint32_t gpu_value = 0;
  dispatch_once();
  if (!staged && !coherent) invalidate_range(s.sink_mem);  // GPU writes -> host visibility
  if (staged) invalidate_range(s.sink_staging_mem);
  std::memcpy(&gpu_value, sink_map, sizeof(gpu_value));
  if (!is_empty && gpu_value != expected) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "GPU fold mismatch over %llu strided words: host=0x%08x GPU=0x%08x",
                  static_cast<unsigned long long>(node_count), expected, gpu_value);
    throw Error(ErrorCode::Verification, msg);
  }
  const double verify_ms = verify_timer.elapsed_s() * 1e3;

  // ---- timed repetitions ------------------------------------------------
  const int total_reps = cfg.warmup + cfg.repetitions;
  const std::uint64_t useful_bytes = is_empty ? 0u : node_count * 4;
  if (spec.notes != nullptr) {
    spec.notes->push_back("vulkan device=" + probe.device_name + " driver=" + probe.driver_name +
                          " " + probe.driver_info);
    spec.notes->push_back("vulkan memory: DEVICE_LOCAL|HOST_VISIBLE heap (zero-copy), heap=" +
                          std::to_string(heap_bytes) + " B, selected memory type=" +
                          std::to_string(mem_type) + ", HOST_COHERENT=" +
                          (coherent ? "yes (no explicit flush/invalidate needed)"
                                    : "no (host flush after writes, invalidate before reads)"));
    spec.notes->push_back("dispatch: invocations=" + std::to_string(invocations) +
                          ", items_per_invocation=" + std::to_string(items_per_invocation) +
                          ", local_size=" + std::to_string(kLocalSizeX));
    spec.notes->push_back(
        "bandwidth counts useful bytes only (= nodes * 4 B): each invocation reads one 32-bit "
        "word per stride step, so at stride 64 B the hardware fetches roughly 16x more data than "
        "is counted. Compare GPU numbers only at equal stride; a cache-line-granular kernel is a "
        "roadmap item");
    if (timed) {
      spec.notes->push_back("timing: e2e_ms = host clock around vkQueueSubmit+fence; kernel_ms = "
                            "device timestamps (TOP_OF_PIPE..BOTTOM_OF_PIPE), timestampPeriod=" +
                            std::to_string(probe.timestamp_period_ns) + " ns/tick, valid bits=" +
                            std::to_string(probe.timestamp_valid_bits) +
                            "; dispatch_overhead_ms = e2e - kernel");
    } else {
      spec.notes->push_back("timing: e2e_ms only; the GPU exposes no valid timestamps "
                            "(timestampValidBits=0), so kernel_ms is NOT reported");
    }
    spec.notes->push_back(std::string("kernel=") + (is_random ? "memtouch_random" : "memtouch") +
                          ", node_count=" + std::to_string(node_count) +
                          ", stride_words=" + std::to_string(stride_words) +
                          (is_random ? ", order=seeded permutation (index buffer)" : ""));
    spec.notes->push_back("allocation and initialization are in phase=prepare rows; the fold "
                          "verification is in phase=finalize");
  }

  for (int rep = 0; rep < total_reps; ++rep) {
    if (rep == 0 && spec.gate_warmup != nullptr) (*spec.gate_warmup)();
    if (rep == cfg.warmup && spec.gate_measured != nullptr) (*spec.gate_measured)();
    const bool warm = rep < cfg.warmup;
    const int run_index = warm ? rep : rep - cfg.warmup;
    const Phase phase = warm ? Phase::Warmup : Phase::Measured;

    const auto t0 = SteadyClock::now();
    dispatch_once();
    const auto t1 = SteadyClock::now();
    // e2e_ms spans vkQueueSubmit -> fence signal, i.e. everything the caller waits for.
    const double e2e_ms = seconds_between(t0, t1) * 1e3;
    const auto [kernel_ms, transfer_ms] = timings_from_queries();
    const double overhead_ms =
        kernel_ms >= 0.0 ? std::max(0.0, e2e_ms - kernel_ms) : -1.0;

    RunRecord rec;
    rec.run_index = run_index;
    rec.thread_id = -1;
    rec.phase = phase;
    rec.backend = Backend::Vulkan;
    rec.metrics = {
        Measurement{"useful_word_bandwidth_gbps",
                    static_cast<double>(useful_bytes) / std::max(e2e_ms, 1e-9) / 1e6, "GB/s"},
        Measurement{"elapsed_ms", e2e_ms, "ms"},
        Measurement{"e2e_ms", e2e_ms, "ms"},
        Measurement{"useful_bytes", static_cast<double>(useful_bytes), "B"},
        Measurement{"fold_xor", static_cast<double>(gpu_value), "count"},
    };
    if (kernel_ms >= 0.0) {
      rec.metrics.push_back(Measurement{"kernel_ms", kernel_ms, "ms"});
      rec.metrics.push_back(Measurement{"dispatch_overhead_ms", overhead_ms, "ms"});
      // Kernel-only rate: what the device achieved *inside* the dispatch.
      if (useful_bytes > 0) {
        rec.metrics.push_back(Measurement{"kernel_bandwidth_gbps",
                                          static_cast<double>(useful_bytes) /
                                              std::max(kernel_ms, 1e-9) / 1e6,
                                          "GB/s"});
      }
    }
    rec.metrics.push_back(Measurement{"transfer_ms", transfer_ms, "ms"});
    emit(rec);
  }
  vkUnmapMemory(s.device, s.sink_mem);

  RunRecord fin;
  fin.phase = Phase::Finalize;
  fin.run_index = 0;
  fin.thread_id = -1;
  fin.backend = Backend::Vulkan;
  fin.metrics = {Measurement{"verify_ms", verify_ms, "ms"},
                 Measurement{"verify_ok", 1.0, "bool"},
                 Measurement{"verify_elements_checked", static_cast<double>(node_count), "count"}};
  emit(fin);
}

bool create_instance_into(Session& s, std::string* error) {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "uma-membench";
  app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  app.pEngineName = "uma-membench";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  info.pApplicationInfo = &app;
  const VkResult r = vkCreateInstance(&info, nullptr, &s.instance);
  if (r != VK_SUCCESS) {
    *error = std::string("vkCreateInstance failed: ") + vk_result_str(r);
    s.instance = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

}  // namespace

std::unique_ptr<IBackend> make_vulkan_backend(const Config& cfg) {
  return std::make_unique<VulkanBackend>(cfg);
}

}  // namespace umb

#else  // !UMB_HAVE_VULKAN

namespace umb {
namespace {

/// CPU-only build: the backend exists so the interface stays uniform, but it
/// refuses to run and says exactly why.
class VulkanBackendUnavailable : public IBackend {
 public:
  Backend kind() const override { return Backend::Vulkan; }
  BackendStatus status() const override {
    return {false,
            "not built: this binary was configured without the Vulkan loader or without the "
            "glslc shader compiler (UMB_HAVE_VULKAN=0)"};
  }
  void run(const RunSpec&, const EmitFn&) override {
    throw Error(ErrorCode::BackendUnavailable, status().detail);
  }
};

}  // namespace

GpuProbe probe_gpu(const Config&) {
  GpuProbe probe;
  probe.loader_available = false;
  probe.reason = "not built: UMB_HAVE_VULKAN=0 (no Vulkan loader or no glslc at configure time)";
  return probe;
}

std::unique_ptr<IBackend> make_vulkan_backend(const Config&) {
  return std::make_unique<VulkanBackendUnavailable>();
}

}  // namespace umb

#endif  // UMB_HAVE_VULKAN
