// Vulkan executor for the KV kernels (M5.3).
//
// Each of the five GPU-supported operations has its own shader (shaders/kv_*.comp) whose
// layout and byte accounting match src/kv/kv_model.cpp. The single-threaded CPU reference
// remains the oracle: this file moves data and times dispatches, it never decides what
// "correct" means.
//
// `topk` and `metadata` are intentionally *not* implemented here. They are latency- and
// metadata-bound, so a shader would add risk without adding evidence; the driver refuses
// them on the Vulkan backend with exit code 3 (see kv_experiment.cpp).
//
// Memory modes (M5.2): zero-copy maps one host-visible device-local buffer per operand and
// performs no copies; staged keeps operands in device-local memory and moves them through
// host-coherent staging buffers, timing the H2D/D2H copies separately.

#include "umembench/kv.h"

#include "umembench/error.h"

#if UMB_HAVE_VULKAN
#include "../vulkan_common.h"
#endif

#if UMB_HAVE_VULKAN

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "umembench/error.h"
#include "umembench/timing.h"

namespace umb::kv {
namespace {

const std::uint32_t kScanSpirv[] =
#include "kv_scan_spirv.inc"
    ;
const std::uint32_t kScoringSpirv[] =
#include "kv_scoring_spirv.inc"
    ;
const std::uint32_t kGatherSpirv[] =
#include "kv_gather_spirv.inc"
    ;
const std::uint32_t kCompactSpirv[] =
#include "kv_compact_spirv.inc"
    ;
const std::uint32_t kQuantSpirv[] =
#include "kv_quant_spirv.inc"
    ;

constexpr std::uint32_t kLocalSize = 256;
constexpr std::uint32_t kMaxBindings = 5;

void check(VkResult r, const char* what) {
  if (r != VK_SUCCESS) {
    throw Error(ErrorCode::Runtime, std::string("kv vulkan: ") + what + " failed (" +
                                        std::to_string(static_cast<int>(r)) + ")");
  }
}

/// One operand: host memory, its device buffer and (staged mode) its staging buffer.
struct Operand {
  void* host = nullptr;
  VkDeviceSize bytes = 0;
  bool input = true;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkBuffer staging = VK_NULL_HANDLE;
  VkDeviceMemory staging_memory = VK_NULL_HANDLE;
};

struct Context {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  std::uint32_t family = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;
  VkDescriptorSet desc_set = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkQueryPool query_pool = VK_NULL_HANDLE;
  std::uint32_t query_count = 0;
  std::uint32_t max_workgroups_x = 0;   // VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0]
  std::uint64_t heap_bytes = 0;         // size of the heap the operands live in
  bool coherent = true;
  bool staged = false;
  bool timed = false;
  float timestamp_period_ns = 0.0f;
  std::uint64_t timestamp_mask = ~0ull;
  std::uint32_t mem_type = 0;
  std::uint32_t staging_type = 0;

  ~Context() {
    if (device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(device);
      if (query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(device, query_pool, nullptr);
      if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
      if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
      }
      if (desc_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (set_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
      if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
      if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
      vkDestroyDevice(device, nullptr);
    }
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
  }
};

void create_context(Context& ctx, const Spec& spec) {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "uma-membench-kv";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  info.pApplicationInfo = &app;
  check(vkCreateInstance(&info, nullptr, &ctx.instance), "vkCreateInstance");

  vulkan_common::ComputeDevice chosen;
  std::string device_error;
  if (!vulkan_common::pick_compute_device(ctx.instance, spec.vulkan_device_index,
                                          /*allow_software=*/true, &chosen, &device_error)) {
    throw Error(ErrorCode::BackendUnavailable, "kv vulkan: " + device_error);
  }
  ctx.physical = chosen.physical;
  ctx.family = chosen.queue_family;
  ctx.timestamp_period_ns = chosen.timestamp_period_ns;
  ctx.timestamp_mask = chosen.timestamp_valid_bits >= 64
                           ? ~0ull
                           : ((1ull << chosen.timestamp_valid_bits) - 1ull);
  ctx.timed = chosen.timestamps_supported;
  ctx.max_workgroups_x = chosen.max_workgroups_x;

  const float priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info{};
  queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  queue_info.queueFamilyIndex = ctx.family;
  queue_info.queueCount = 1;
  queue_info.pQueuePriorities = &priority;
  VkDeviceCreateInfo device_info{};
  device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  device_info.queueCreateInfoCount = 1;
  device_info.pQueueCreateInfos = &queue_info;
  check(vkCreateDevice(ctx.physical, &device_info, nullptr, &ctx.device), "vkCreateDevice");
  vkGetDeviceQueue(ctx.device, ctx.family, 0, &ctx.queue);

  VkPhysicalDeviceMemoryProperties mem{};
  vkGetPhysicalDeviceMemoryProperties(ctx.physical, &mem);
  ctx.staged = (spec.gpu_memory == GpuMemoryMode::Staged);
  ctx.mem_type = vulkan_common::find_memory_type(
      mem, 0xFFFFFFFFu,
      ctx.staged ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                 : (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
  ctx.coherent =
      (mem.memoryTypes[ctx.mem_type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
  ctx.heap_bytes = mem.memoryHeaps[mem.memoryTypes[ctx.mem_type].heapIndex].size;
  if (ctx.staged) {
    ctx.staging_type = vulkan_common::find_memory_type(
        mem, 0xFFFFFFFFu,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  }

  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_info.queueFamilyIndex = ctx.family;
  check(vkCreateCommandPool(ctx.device, &pool_info, nullptr, &ctx.pool), "vkCreateCommandPool");
  VkCommandBufferAllocateInfo cmd_info{};
  cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cmd_info.commandPool = ctx.pool;
  cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cmd_info.commandBufferCount = 1;
  check(vkAllocateCommandBuffers(ctx.device, &cmd_info, &ctx.cmd), "vkAllocateCommandBuffers");
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  check(vkCreateFence(ctx.device, &fence_info, nullptr, &ctx.fence), "vkCreateFence");

  if (ctx.timed) {
    VkQueryPoolCreateInfo query_info{};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = 4;
    check(vkCreateQueryPool(ctx.device, &query_info, nullptr, &ctx.query_pool),
          "vkCreateQueryPool");
    ctx.query_count = 4;
  }

  VkDescriptorSetLayoutBinding bindings[kMaxBindings]{};
  for (std::uint32_t i = 0; i < kMaxBindings; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  layout_info.bindingCount = kMaxBindings;
  layout_info.pBindings = bindings;
  check(vkCreateDescriptorSetLayout(ctx.device, &layout_info, nullptr, &ctx.set_layout),
        "vkCreateDescriptorSetLayout");

  VkDescriptorPoolSize size{};
  size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  size.descriptorCount = kMaxBindings;
  VkDescriptorPoolCreateInfo desc_info{};
  desc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  desc_info.maxSets = 1;
  desc_info.poolSizeCount = 1;
  desc_info.pPoolSizes = &size;
  check(vkCreateDescriptorPool(ctx.device, &desc_info, nullptr, &ctx.desc_pool),
        "vkCreateDescriptorPool");
  VkDescriptorSetAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  alloc.descriptorPool = ctx.desc_pool;
  alloc.descriptorSetCount = 1;
  alloc.pSetLayouts = &ctx.set_layout;
  check(vkAllocateDescriptorSets(ctx.device, &alloc, &ctx.desc_set), "vkAllocateDescriptorSets");

  VkPushConstantRange push{};
  push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push.offset = 0;
  push.size = 2 * sizeof(std::uint32_t);
  VkPipelineLayoutCreateInfo pl_info{};
  pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_info.setLayoutCount = 1;
  pl_info.pSetLayouts = &ctx.set_layout;
  pl_info.pushConstantRangeCount = 1;
  pl_info.pPushConstantRanges = &push;
  check(vkCreatePipelineLayout(ctx.device, &pl_info, nullptr, &ctx.pipeline_layout),
        "vkCreatePipelineLayout");
}

const std::uint32_t* shader_for(Op op, std::size_t* words) {
  switch (op) {
    case Op::FullBlockScan: *words = sizeof(kScanSpirv); return kScanSpirv;
    case Op::BlockScoring: *words = sizeof(kScoringSpirv); return kScoringSpirv;
    case Op::GatherBlocks: *words = sizeof(kGatherSpirv); return kGatherSpirv;
    case Op::CopyCompact: *words = sizeof(kCompactSpirv); return kCompactSpirv;
    case Op::QuantDequant: *words = sizeof(kQuantSpirv); return kQuantSpirv;
    default: return nullptr;
  }
}

void create_pipeline(Context& ctx, Op op) {
  std::size_t bytes = 0;
  const std::uint32_t* spirv = shader_for(op, &bytes);
  if (spirv == nullptr) throw Error(ErrorCode::BackendUnavailable, "kv vulkan: unsupported op");
  VkShaderModuleCreateInfo module_info{};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = bytes;
  module_info.pCode = spirv;
  VkShaderModule module = VK_NULL_HANDLE;
  check(vkCreateShaderModule(ctx.device, &module_info, nullptr, &module), "vkCreateShaderModule");
  VkComputePipelineCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  info.stage.module = module;
  info.stage.pName = "main";
  info.layout = ctx.pipeline_layout;
  check(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &info, nullptr, &ctx.pipeline),
        "vkCreateComputePipelines");
  vkDestroyShaderModule(ctx.device, module, nullptr);
}

void create_operand(Context& ctx, Operand& op) {
  if (op.bytes == 0) return;
  VkBufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  info.size = op.bytes;
  info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  check(vkCreateBuffer(ctx.device, &info, nullptr, &op.buffer), "vkCreateBuffer");
  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(ctx.device, op.buffer, &req);
  VkMemoryAllocateInfo alloc{};
  alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc.allocationSize = req.size;
  alloc.memoryTypeIndex = ctx.mem_type;
  check(vkAllocateMemory(ctx.device, &alloc, nullptr, &op.memory), "vkAllocateMemory");
  check(vkBindBufferMemory(ctx.device, op.buffer, op.memory, 0), "vkBindBufferMemory");

  if (ctx.staged) {
    VkBufferCreateInfo stage_info = info;
    stage_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(vkCreateBuffer(ctx.device, &stage_info, nullptr, &op.staging),
          "vkCreateBuffer(staging)");
    VkMemoryRequirements stage_req{};
    vkGetBufferMemoryRequirements(ctx.device, op.staging, &stage_req);
    VkMemoryAllocateInfo stage_alloc = alloc;
    stage_alloc.allocationSize = stage_req.size;
    stage_alloc.memoryTypeIndex = ctx.staging_type;
    check(vkAllocateMemory(ctx.device, &stage_alloc, nullptr, &op.staging_memory),
          "vkAllocateMemory(staging)");
    check(vkBindBufferMemory(ctx.device, op.staging, op.staging_memory, 0),
          "vkBindBufferMemory(staging)");
  }
}

void upload_operand(Context& ctx, Operand& op) {
  if (op.bytes == 0) return;
  // Zero-copy: write straight into the mapped device-visible buffer.
  // Staged: write into the staging buffer; the H2D copy happens in the command buffer so it
  // is part of the measured window.
  VkDeviceMemory target = ctx.staged ? op.staging_memory : op.memory;
  void* mapped = nullptr;
  check(vkMapMemory(ctx.device, target, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
  std::memcpy(mapped, op.host, static_cast<std::size_t>(op.bytes));
  if (!ctx.staged && !ctx.coherent) {
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = op.memory;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    check(vkFlushMappedMemoryRanges(ctx.device, 1, &range), "vkFlushMappedMemoryRanges");
  }
  vkUnmapMemory(ctx.device, target);
}

void download_operand(Context& ctx, Operand& op) {
  if (op.bytes == 0) return;
  VkDeviceMemory source = ctx.staged ? op.staging_memory : op.memory;
  void* mapped = nullptr;
  check(vkMapMemory(ctx.device, source, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
  if (!ctx.coherent) {
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = source;
    range.offset = 0;
    range.size = VK_WHOLE_SIZE;
    check(vkInvalidateMappedMemoryRanges(ctx.device, 1, &range),
          "vkInvalidateMappedMemoryRanges");
  }
  std::memcpy(op.host, mapped, static_cast<std::size_t>(op.bytes));
  vkUnmapMemory(ctx.device, source);
}

}  // namespace

bool kv_gpu_supports(Op op) {
  return op == Op::FullBlockScan || op == Op::BlockScoring || op == Op::GatherBlocks ||
         op == Op::CopyCompact || op == Op::QuantDequant;
}

GpuKvPass run_kv_op_gpu(const Spec& spec, Workspace& ws, int total_reps,
                        const PassGates* gates, int warmup) {
  const Geometry& g = spec.geometry;
  GpuKvPass pass;
  const std::uint64_t k = ws.selected.empty() ? spec.selected() : ws.selected.size();
  const std::uint64_t block_words = (g.block_bytes() + 3) / 4;
  const std::uint32_t fp16 = (g.dtype == DType::Fp16) ? 1u : 0u;

  Context ctx;
  create_context(ctx, spec);
  create_pipeline(ctx, spec.op);

  // Operands in binding order for each shader.
  std::vector<Operand> operands;
  std::uint64_t scan_result_storage = 0;
  switch (spec.op) {
    case Op::FullBlockScan: {
      Operand data;
      data.host = ws.pool;
      data.bytes = g.pool_bytes();
      data.input = true;
      Operand result;
      result.host = &scan_result_storage;
      result.bytes = sizeof(std::uint64_t);
      result.input = false;
      operands = {data, result};
      break;
    }
    case Op::BlockScoring: {
      Operand data{ws.pool, g.pool_bytes(), true, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                   VK_NULL_HANDLE};
      Operand scores{ws.scores, g.score_bytes(), false, VK_NULL_HANDLE, VK_NULL_HANDLE,
                     VK_NULL_HANDLE, VK_NULL_HANDLE};
      operands = {data, scores};
      break;
    }
    case Op::GatherBlocks: {
      Operand src{ws.pool, g.pool_bytes(), true, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                  VK_NULL_HANDLE};
      Operand dst{ws.dst, k * g.block_bytes(), false, VK_NULL_HANDLE, VK_NULL_HANDLE,
                  VK_NULL_HANDLE, VK_NULL_HANDLE};
      Operand sel{ws.selected.data(), k * sizeof(std::uint32_t), true, VK_NULL_HANDLE,
                  VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
      operands = {src, dst, sel};
      break;
    }
    case Op::CopyCompact: {
      Operand src{ws.pool, g.pool_bytes(), true, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                  VK_NULL_HANDLE};
      Operand dst{ws.dst, k * g.block_bytes(), false, VK_NULL_HANDLE, VK_NULL_HANDLE,
                  VK_NULL_HANDLE, VK_NULL_HANDLE};
      Operand sel{ws.selected.data(), k * sizeof(std::uint32_t), true, VK_NULL_HANDLE,
                  VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
      Operand meta_in{ws.metadata, g.metadata_bytes(), true, VK_NULL_HANDLE, VK_NULL_HANDLE,
                      VK_NULL_HANDLE, VK_NULL_HANDLE};
      Operand meta_out{ws.dst_meta, k * kMetaBytes, false, VK_NULL_HANDLE, VK_NULL_HANDLE,
                       VK_NULL_HANDLE, VK_NULL_HANDLE};
      operands = {src, dst, sel, meta_in, meta_out};
      break;
    }
    case Op::QuantDequant: {
      Operand src{ws.pool, g.pool_bytes(), true, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                  VK_NULL_HANDLE};
      const std::uint64_t elements = k * g.elements_per_block();
      Operand quant{ws.quant_i8, (elements + 3) / 4 * sizeof(std::uint32_t), false, VK_NULL_HANDLE,
                    VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
      Operand out{ws.quant_out, elements * sizeof(float), false, VK_NULL_HANDLE, VK_NULL_HANDLE,
                  VK_NULL_HANDLE, VK_NULL_HANDLE};
      Operand sel{ws.selected.data(), k * sizeof(std::uint32_t), true, VK_NULL_HANDLE,
                  VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
      operands = {src, quant, out, sel};
      break;
    }
    default:
      throw Error(ErrorCode::BackendUnavailable, "kv vulkan: unsupported op");
  }

  // Pre-flight the device heap. Without this a too-large geometry fails inside
  // vkAllocateMemory, where the message does not say which limit was hit (budget, device
  // heap, or the extra staging copy that staged mode needs).
  {
    std::uint64_t device_bytes = 0;
    for (const auto& op : operands) device_bytes += op.bytes;
    const std::uint64_t staging_bytes = ctx.staged ? device_bytes : 0;
    if (device_bytes > ctx.heap_bytes) {
      throw Error(ErrorCode::Config,
                  "kv vulkan: this geometry needs " + std::to_string(device_bytes) +
                      " B of device memory + " + std::to_string(staging_bytes) +
                      " B of staging, but the selected heap holds " +
                      std::to_string(ctx.heap_bytes) +
                      " B; use a smaller pool, zero-copy, or --backend cpu");
    }
  }

  for (auto& op : operands) create_operand(ctx, op);
  for (auto& op : operands) {
    if (op.input) upload_operand(ctx, op);
  }

  VkDescriptorBufferInfo infos[kMaxBindings]{};
  VkWriteDescriptorSet writes[kMaxBindings]{};
  for (std::uint32_t i = 0; i < kMaxBindings; ++i) {
    const Operand& op = operands[std::min<std::size_t>(i, operands.size() - 1)];
    infos[i].buffer = op.buffer;
    infos[i].offset = 0;
    infos[i].range = VK_WHOLE_SIZE;
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = ctx.desc_set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  vkUpdateDescriptorSets(ctx.device, kMaxBindings, writes, 0, nullptr);

  // Workgroup count and push constants per operation.
  std::uint32_t groups = 1;
  std::uint32_t params[2] = {0, 0};
  const std::uint64_t pool_words = g.pool_bytes() / 4;
  switch (spec.op) {
    case Op::FullBlockScan:
      groups = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          (pool_words + kLocalSize - 1) / kLocalSize, 4096));
      params[0] = static_cast<std::uint32_t>(pool_words);
      params[1] = fp16;
      break;
    case Op::BlockScoring:
      groups = static_cast<std::uint32_t>(g.blocks());
      params[0] = static_cast<std::uint32_t>(block_words);
      params[1] = fp16;
      break;
    case Op::QuantDequant:
      groups = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, k));
      params[0] = static_cast<std::uint32_t>(block_words);
      params[1] = fp16;
      break;
    case Op::GatherBlocks:
      groups = static_cast<std::uint32_t>((k * block_words + kLocalSize - 1) / kLocalSize);
      params[0] = static_cast<std::uint32_t>(block_words);
      params[1] = static_cast<std::uint32_t>(k);
      break;
    case Op::CopyCompact:
      groups = static_cast<std::uint32_t>((k * block_words + k * 4 + kLocalSize - 1) / kLocalSize);
      params[0] = static_cast<std::uint32_t>(block_words);
      params[1] = static_cast<std::uint32_t>(k);
      break;
    default:
      break;
  }

  // A dispatch with more workgroups than the device allows is an invalid call (undefined
  // behaviour, usually device-lost). Scoring and quant use one workgroup per block, so a
  // large geometry can reach this: the mistral_7b_32k profile needs 65536 workgroups, which
  // is one over the 65535 that many devices report.
  if (ctx.max_workgroups_x != 0 && groups > ctx.max_workgroups_x) {
    throw Error(ErrorCode::Config,
                "kv vulkan: this geometry needs " + std::to_string(groups) +
                    " workgroups, the device allows " + std::to_string(ctx.max_workgroups_x) +
                    "; reduce tokens/layers or run with --backend cpu");
  }

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  check(vkBeginCommandBuffer(ctx.cmd, &begin), "vkBeginCommandBuffer");

  vkCmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipeline);
  vkCmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipeline_layout, 0, 1,
                          &ctx.desc_set, 0, nullptr);
  vkCmdPushConstants(ctx.cmd, ctx.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                     sizeof(params), params);

  // The scan accumulates into result[0]; clear it inside the command buffer so every
  // submission starts from zero (and outside the timed region).
  if (spec.op == Op::FullBlockScan) {
    vkCmdFillBuffer(ctx.cmd, operands[1].buffer, 0, VK_WHOLE_SIZE, 0);
    VkMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
  }

  const auto barrier = [&ctx](VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                              VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(ctx.cmd, src_stage, dst_stage, 0, 1, &b, 0, nullptr, 0, nullptr);
  };

  if (ctx.timed) {
    vkCmdResetQueryPool(ctx.cmd, ctx.query_pool, 0, 4);
    vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx.query_pool, 0);
  }
  if (ctx.staged) {
    for (auto& op : operands) {
      if (!op.input || op.bytes == 0) continue;
      VkBufferCopy region{};
      region.size = op.bytes;
      vkCmdCopyBuffer(ctx.cmd, op.staging, op.buffer, 1, &region);
    }
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (ctx.timed) vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx.query_pool, 1);
  }
  vkCmdDispatch(ctx.cmd, groups, 1, 1);
  if (ctx.timed) {
    vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx.query_pool,
                        ctx.staged ? 2u : 1u);
  }
  if (ctx.staged) {
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    for (auto& op : operands) {
      if (op.input || op.bytes == 0) continue;
      VkBufferCopy region{};
      region.size = op.bytes;
      vkCmdCopyBuffer(ctx.cmd, op.buffer, op.staging, 1, &region);
    }
    if (ctx.timed) vkCmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx.query_pool, 3);
  }
  check(vkEndCommandBuffer(ctx.cmd), "vkEndCommandBuffer");

  pass.reps.resize(static_cast<std::size_t>(total_reps));
  for (int rep = 0; rep < total_reps; ++rep) {
    // Contention gates: one before the first dispatch and one before the first measured
    // dispatch, matching the CPU-side repetition harness.
    if (gates != nullptr && rep == 0 && gates->warmup) gates->warmup();
    if (gates != nullptr && rep == warmup && gates->measured) gates->measured();
    check(vkResetFences(ctx.device, 1, &ctx.fence), "vkResetFences");
    const auto t0 = SteadyClock::now();
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &ctx.cmd;
    check(vkQueueSubmit(ctx.queue, 1, &submit, ctx.fence), "vkQueueSubmit");
    check(vkWaitForFences(ctx.device, 1, &ctx.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    const auto t1 = SteadyClock::now();

    GpuRepTiming timing;
    timing.e2e_ms = seconds_between(t0, t1) * 1e3;
    if (ctx.timed) {
      std::uint64_t stamps[4] = {0, 0, 0, 0};
      check(vkGetQueryPoolResults(ctx.device, ctx.query_pool, 0, ctx.staged ? 4u : 2u,
                                  sizeof(stamps[0]) * (ctx.staged ? 4u : 2u), stamps,
                                  sizeof(stamps[0]),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
            "vkGetQueryPoolResults");
      const auto ticks_to_ms = [&ctx](std::uint64_t ticks) {
        return static_cast<double>(ticks) *
               static_cast<double>(ctx.timestamp_period_ns) * 1e-6;
      };
      if (ctx.staged) {
        timing.transfer_ms = ticks_to_ms(((stamps[1] - stamps[0]) & ctx.timestamp_mask) +
                                         ((stamps[3] - stamps[2]) & ctx.timestamp_mask));
        timing.kernel_ms = ticks_to_ms((stamps[2] - stamps[1]) & ctx.timestamp_mask);
      } else {
        timing.kernel_ms = ticks_to_ms((stamps[1] - stamps[0]) & ctx.timestamp_mask);
        timing.transfer_ms = 0.0;
      }
    }
    pass.reps[static_cast<std::size_t>(rep)] = timing;
  }

  for (auto& op : operands) {
    if (!op.input) download_operand(ctx, op);
  }
  pass.checksum = scan_result_storage;
  pass.memory_mode = std::string(to_string(ctx.staged ? GpuMemoryMode::Staged
                                                      : GpuMemoryMode::ZeroCopy));
  {
    VkPhysicalDeviceMemoryProperties mem{};
    vkGetPhysicalDeviceMemoryProperties(ctx.physical, &mem);
    pass.memory_type_flags = vulkan_common::memory_flags_string(mem, ctx.mem_type);
    pass.heap_index = mem.memoryTypes[ctx.mem_type].heapIndex;
  }
  pass.timestamp_supported = ctx.timed;
  pass.timestamp_period_ns = ctx.timestamp_period_ns;
  return pass;
}

std::string verify_gpu_against_reference(const Spec& spec, Workspace& ws, std::uint64_t checksum,
                                         const OpOutcome& reference) {
  const Geometry& g = spec.geometry;
  const std::uint64_t k = ws.selected.size();
  const double fp16_tol = 1e-3;
  const double fp32_tol = 1e-4;
  const double tol = (g.dtype == DType::Fp16) ? fp16_tol : fp32_tol;

  switch (spec.op) {
    case Op::FullBlockScan:
      if (checksum != reference.checksum) {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "scan fold 0x%016llx != reference 0x%016llx (word count %llu)",
                      static_cast<unsigned long long>(checksum),
                      static_cast<unsigned long long>(reference.checksum),
                      static_cast<unsigned long long>(g.pool_bytes() / 4));
        return buf;
      }
      return {};
    case Op::BlockScoring: {
      const auto* gpu = reinterpret_cast<const float*>(ws.scores);
      const auto* ref = reinterpret_cast<const float*>(ws.ref_scores);
      std::uint64_t bad = 0;
      double worst = 0.0;
      for (std::uint64_t i = 0; i < g.blocks(); ++i) {
        const double diff = std::fabs(static_cast<double>(gpu[i]) - static_cast<double>(ref[i]));
        worst = std::max(worst, diff);
        if (diff > tol * std::max(1.0, std::fabs(static_cast<double>(ref[i])))) ++bad;
      }
      if (bad != 0) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "scoring: %llu of %llu block scores differ beyond %g (worst %.6g)",
                      static_cast<unsigned long long>(bad),
                      static_cast<unsigned long long>(g.blocks()), tol, worst);
        return buf;
      }
      return {};
    }
    case Op::GatherBlocks: {
      if (std::memcmp(ws.dst, ws.ref_dst, static_cast<std::size_t>(k * g.block_bytes())) != 0) {
        return "gather: destination bytes differ from the reference";
      }
      return {};
    }
    case Op::CopyCompact: {
      if (std::memcmp(ws.dst, ws.ref_dst, static_cast<std::size_t>(k * g.block_bytes())) != 0) {
        return "compact: destination bytes differ from the reference";
      }
      if (std::memcmp(ws.dst_meta, ws.ref_dst_meta, static_cast<std::size_t>(k * kMetaBytes)) !=
          0) {
        return "compact: metadata table differs from the reference";
      }
      return {};
    }
    case Op::QuantDequant: {
      const std::uint64_t elements = k * g.elements_per_block();
      std::uint64_t bad_bytes = 0;
      for (std::uint64_t i = 0; i < elements; ++i) {
        const int diff = std::abs(static_cast<int>(ws.quant_i8[i]) -
                                  static_cast<int>(ws.ref_quant_i8[i]));
        // Rounding at an exact .5 may land one step apart between the GPU's emulated
        // round-half-away-from-zero and the CPU's lround; one LSB is accepted, two is a bug.
        if (diff > 1) ++bad_bytes;
      }
      if (bad_bytes != 0) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "quant: %llu of %llu int8 values differ by more than 1 LSB",
                      static_cast<unsigned long long>(bad_bytes),
                      static_cast<unsigned long long>(elements));
        return buf;
      }
      std::uint64_t bad_floats = 0;
      double worst = 0.0;
      for (std::uint64_t i = 0; i < elements; ++i) {
        const double diff = std::fabs(static_cast<double>(ws.quant_out[i]) -
                                      static_cast<double>(ws.ref_quant_out[i]));
        worst = std::max(worst, diff);
        if (diff > fp16_tol) ++bad_floats;
      }
      if (bad_floats != 0) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "quant: %llu of %llu dequantized values differ beyond %g (worst %.6g)",
                      static_cast<unsigned long long>(bad_floats),
                      static_cast<unsigned long long>(elements), fp16_tol, worst);
        return buf;
      }
      return {};
    }
    default:
      return "op not supported on the GPU";
  }
}

}  // namespace umb::kv

#else  // !UMB_HAVE_VULKAN

namespace umb::kv {

bool kv_gpu_supports(Op) { return false; }

GpuKvPass run_kv_op_gpu(const Spec&, Workspace&, int, const PassGates*, int) {
  throw Error(ErrorCode::BackendUnavailable,
              "kv --backend vulkan: this binary was built without the Vulkan loader or glslc");
}

std::string verify_gpu_against_reference(const Spec&, Workspace&, std::uint64_t, const OpOutcome&) {
  return "kv --backend vulkan: not built with Vulkan support";
}

}  // namespace umb::kv

#endif  // UMB_HAVE_VULKAN
