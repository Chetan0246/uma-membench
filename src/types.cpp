#include "umembench/types.h"

#include <algorithm>

namespace umb {
namespace {

std::string normalized(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '-') {
      out.push_back('_');
    } else {
      out.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
  }
  return out;
}

}  // namespace

std::string_view to_string(Backend v) {
  switch (v) {
    case Backend::Auto: return "auto";
    case Backend::Cpu: return "cpu";
    case Backend::Vulkan: return "vulkan";
  }
  return "unknown";
}

std::string_view to_string(Workload v) {
  switch (v) {
    case Workload::SequentialRead: return "sequential_read";
    case Workload::SequentialWrite: return "sequential_write";
    case Workload::SequentialRmw: return "sequential_rmw";
    case Workload::StridedRead: return "strided_read";
    case Workload::StridedWrite: return "strided_write";
    case Workload::RandomRead: return "random_read";
    case Workload::RandomWrite: return "random_write";
    case Workload::PointerChase: return "pointer_chase";
    case Workload::StreamCopy: return "stream_copy";
    case Workload::KvFullBlockScan: return "kv_full_block_scan";
    case Workload::KvBlockScoring: return "kv_block_scoring";
    case Workload::KvTopKSelection: return "kv_topk_selection";
    case Workload::KvGatherBlocks: return "kv_gather_blocks";
    case Workload::KvCopyCompact: return "kv_copy_compact";
    case Workload::KvQuantDequant: return "kv_quant_dequant";
    case Workload::KvMetadataTraversal: return "kv_metadata_traversal";
    case Workload::GpuEmptyDispatch: return "gpu_empty_dispatch";
  }
  return "unknown";
}

std::string_view cli_name(Workload v) {
  switch (v) {
    case Workload::SequentialRead: return "sequential-read";
    case Workload::SequentialWrite: return "sequential-write";
    case Workload::SequentialRmw: return "sequential-rmw";
    case Workload::StridedRead: return "strided-read";
    case Workload::StridedWrite: return "strided-write";
    case Workload::RandomRead: return "random-read";
    case Workload::RandomWrite: return "random-write";
    case Workload::PointerChase: return "pointer-chase";
    case Workload::StreamCopy: return "stream-copy";
    case Workload::KvFullBlockScan: return "kv-full-block-scan";
    case Workload::KvBlockScoring: return "kv-block-scoring";
    case Workload::KvTopKSelection: return "kv-topk-selection";
    case Workload::KvGatherBlocks: return "kv-gather-blocks";
    case Workload::KvCopyCompact: return "kv-copy-compact";
    case Workload::KvQuantDequant: return "kv-quant-dequant";
    case Workload::KvMetadataTraversal: return "kv-metadata-traversal";
    case Workload::GpuEmptyDispatch: return "empty-dispatch";
  }
  return "unknown";
}

std::string_view to_string(GpuMemoryMode mode) {
  switch (mode) {
    case GpuMemoryMode::ZeroCopy: return "zero-copy";
    case GpuMemoryMode::Staged: return "staged";
  }
  return "unknown";
}

bool parse_gpu_memory(std::string_view s, GpuMemoryMode& out) {
  const std::string v = normalized(s);
  if (v == "zero_copy" || v == "zerocopy" || v == "zc") {
    out = GpuMemoryMode::ZeroCopy;
    return true;
  }
  if (v == "staged" || v == "stage" || v == "staging") {
    out = GpuMemoryMode::Staged;
    return true;
  }
  return false;
}

std::string_view to_string(Pattern v) {
  switch (v) {
    case Pattern::Sequential: return "sequential";
    case Pattern::Stride: return "stride";
    case Pattern::Random: return "random";
  }
  return "unknown";
}

std::string_view to_string(Phase v) {
  switch (v) {
    case Phase::Prepare: return "prepare";
    case Phase::Warmup: return "warmup";
    case Phase::Measured: return "measured";
    case Phase::Finalize: return "finalize";
  }
  return "unknown";
}

bool parse_backend(std::string_view s, Backend& out) {
  const std::string v = normalized(s);
  if (v == "auto") { out = Backend::Auto; return true; }
  if (v == "cpu") { out = Backend::Cpu; return true; }
  if (v == "vulkan" || v == "gpu") { out = Backend::Vulkan; return true; }
  return false;
}

bool parse_workload(std::string_view s, Workload& out) {
  const std::string v = normalized(s);
  if (v == "sequential_read" || v == "seq_read" || v == "sequentialread") {
    out = Workload::SequentialRead;
    return true;
  }
  if (v == "sequential_write" || v == "seq_write") {
    out = Workload::SequentialWrite;
    return true;
  }
  if (v == "sequential_rmw" || v == "seq_rmw" || v == "read_modify_write" || v == "rmw") {
    out = Workload::SequentialRmw;
    return true;
  }
  if (v == "strided_read" || v == "stride_read" || v == "stream_read") {
    // stream_read was M0's name for "read with a configurable stride"; the
    // behaviour is unchanged, so it stays a valid alias.
    out = Workload::StridedRead;
    return true;
  }
  if (v == "strided_write" || v == "stride_write" || v == "stream_write") {
    out = Workload::StridedWrite;
    return true;
  }
  if (v == "random_read" || v == "rand_read") { out = Workload::RandomRead; return true; }
  if (v == "random_write" || v == "rand_write") { out = Workload::RandomWrite; return true; }
  if (v == "pointer_chase" || v == "chase" || v == "latency_chase" || v == "latency") {
    out = Workload::PointerChase;
    return true;
  }
  if (v == "stream_copy" || v == "copy") { out = Workload::StreamCopy; return true; }
  if (v == "kv_full_block_scan" || v == "kv_scan" || v == "scan") {
    out = Workload::KvFullBlockScan;
    return true;
  }
  if (v == "kv_block_scoring" || v == "kv_scoring" || v == "scoring") {
    out = Workload::KvBlockScoring;
    return true;
  }
  if (v == "kv_topk_selection" || v == "kv_topk" || v == "topk") {
    out = Workload::KvTopKSelection;
    return true;
  }
  if (v == "kv_gather_blocks" || v == "kv_gather" || v == "gather") {
    out = Workload::KvGatherBlocks;
    return true;
  }
  if (v == "kv_copy_compact" || v == "kv_compact" || v == "compact") {
    out = Workload::KvCopyCompact;
    return true;
  }
  if (v == "kv_quant_dequant" || v == "kv_quant" || v == "quant") {
    out = Workload::KvQuantDequant;
    return true;
  }
  if (v == "kv_metadata_traversal" || v == "kv_metadata" || v == "metadata") {
    out = Workload::KvMetadataTraversal;
    return true;
  }
  if (v == "empty_dispatch" || v == "empty-dispatch" || v == "empty") {
    out = Workload::GpuEmptyDispatch;
    return true;
  }
  return false;
}

bool is_kv_workload(Workload w) {
  switch (w) {
    case Workload::KvFullBlockScan:
    case Workload::KvBlockScoring:
    case Workload::KvTopKSelection:
    case Workload::KvGatherBlocks:
    case Workload::KvCopyCompact:
    case Workload::KvQuantDequant:
    case Workload::KvMetadataTraversal:
      return true;
    default:
      return false;
  }
}

bool parse_pattern(std::string_view s, Pattern& out) {
  const std::string v = normalized(s);
  if (v == "sequential" || v == "seq") { out = Pattern::Sequential; return true; }
  if (v == "stride") { out = Pattern::Stride; return true; }
  if (v == "random" || v == "rand") { out = Pattern::Random; return true; }
  return false;
}

bool workload_uses_stride(Workload w) {
  switch (w) {
    case Workload::SequentialRead:
    case Workload::SequentialWrite:
    case Workload::SequentialRmw:
      return false;
    case Workload::StridedRead:
    case Workload::StridedWrite:
    case Workload::RandomRead:
    case Workload::RandomWrite:
    case Workload::PointerChase:
    case Workload::StreamCopy:
      return true;
    default:
      // KV workloads use the block size as their stride; the generic flags are
      // not applicable and validate() rejects them for these workloads.
      return true;
  }
  return true;
}

bool workload_is_read(Workload w) {
  switch (w) {
    case Workload::SequentialRead:
    case Workload::StridedRead:
    case Workload::RandomRead:
    case Workload::StreamCopy:
      return true;
    default:
      return false;
  }
}

bool workload_is_write(Workload w) {
  switch (w) {
    case Workload::SequentialWrite:
    case Workload::StridedWrite:
    case Workload::RandomWrite:
    case Workload::SequentialRmw:
    case Workload::StreamCopy:
      return true;
    default:
      return false;
  }
}

bool workload_is_random(Workload w) {
  return w == Workload::RandomRead || w == Workload::RandomWrite || w == Workload::PointerChase;
}

Pattern implied_pattern(Workload w) {
  switch (w) {
    case Workload::SequentialRead:
    case Workload::SequentialWrite:
    case Workload::SequentialRmw:
      return Pattern::Sequential;
    case Workload::StridedRead:
    case Workload::StridedWrite:
    case Workload::StreamCopy:
      return Pattern::Stride;
    case Workload::RandomRead:
    case Workload::RandomWrite:
    case Workload::PointerChase:
      return Pattern::Random;
    // KV workloads carry their access order in the KV spec (sequential / strided /
    // random over blocks), not in the generic `pattern` field; the KV driver sets
    // `Config::pattern` itself from `Access`.
    case Workload::KvFullBlockScan:
    case Workload::KvBlockScoring:
    case Workload::KvTopKSelection:
    case Workload::KvGatherBlocks:
    case Workload::KvCopyCompact:
    case Workload::KvQuantDequant:
    case Workload::KvMetadataTraversal:
    case Workload::GpuEmptyDispatch:
      return Pattern::Sequential;
  }
  return Pattern::Sequential;
}

std::string transfer_definition(Workload w) {
  switch (w) {
    case Workload::SequentialRead:
    case Workload::StridedRead:
    case Workload::RandomRead:
      return "bytes_transferred = elements * 8 B (one 64-bit load per element). "
             "This is effective bandwidth over useful bytes; hardware may fetch whole "
             "cache lines, so it is not DRAM-level traffic.";
    case Workload::SequentialWrite:
    case Workload::StridedWrite:
    case Workload::RandomWrite:
      return "bytes_transferred = elements * 8 B (one 64-bit store per element). "
             "A store to a non-resident line also fetches it (RFO), so effective "
             "bandwidth is not DRAM traffic.";
    case Workload::SequentialRmw:
      return "bytes_transferred = elements * 16 B (one 64-bit load plus one 64-bit "
             "store per element). Read-modify-write traffic is counted twice by "
             "definition; it is effective, not DRAM, bandwidth.";
    case Workload::StreamCopy:
      return "bytes_transferred = elements * 16 B (src read + dst write per element). "
             "Effective bandwidth, not DRAM traffic.";
    case Workload::PointerChase:
      return "no throughput is reported: pointer_chase measures dependent-load latency "
             "(latency_ns_per_access = elapsed / hops).";
    // KV accounting is operation-specific and lives in kv::traffic_definition(), which
    // is what a KV experiment records in metadata.kv.traffic.definition.
    case Workload::KvFullBlockScan:
    case Workload::KvBlockScoring:
    case Workload::KvTopKSelection:
    case Workload::KvGatherBlocks:
    case Workload::KvCopyCompact:
    case Workload::KvQuantDequant:
    case Workload::KvMetadataTraversal:
      return "KV-shaped operation: see metadata.kv.traffic.definition and "
             "docs/kv_workload_model.md §4 for the exact byte accounting.";
    case Workload::GpuEmptyDispatch:
      return "no bytes are transferred: this workload exists only to measure the minimum "
             "dispatch cost (T_dispatch_min) of one workgroup.";
  }
  return "";
}

std::string transfer_definition_for(Workload w, Backend b) {
  if (b != Backend::Vulkan) return transfer_definition(w);
  switch (w) {
    case Workload::StridedRead:
    case Workload::SequentialRead:
    case Workload::RandomRead:
      return "useful_bytes = nodes * 4 B (one 32-bit word per visited node, nodes = "
             "working_set / stride). The GPU kernel reads 4 B per node, so at stride 8 B half of "
             "each 8 B element is read and at stride 64 B one word per cache line; the hardware "
             "fetches whole lines, so this is useful-word bandwidth, not DRAM traffic.";
    default:
      return transfer_definition(w);
  }
}

std::uint64_t counted_bytes_per_pass(Workload w, std::uint64_t working_set_bytes,
                                     std::uint64_t stride_bytes) {
  if (stride_bytes == 0) return 0;
  const std::uint64_t elements = working_set_bytes / stride_bytes;
  const std::uint64_t useful = elements * kAccessWidthBytes;
  switch (w) {
    case Workload::SequentialRmw:
    case Workload::StreamCopy:
      return 2 * useful;  // one load + one store per element
    case Workload::PointerChase:
      return 0;  // latency workload: no throughput claim
    // KV workloads use their own accounting (kv::expected_traffic); the generic
    // stride-based rule does not apply, so it reports zero rather than a guess.
    case Workload::KvFullBlockScan:
    case Workload::KvBlockScoring:
    case Workload::KvTopKSelection:
    case Workload::KvGatherBlocks:
    case Workload::KvCopyCompact:
    case Workload::KvQuantDequant:
    case Workload::KvMetadataTraversal:
    case Workload::GpuEmptyDispatch:
      return 0;
    default:
      return useful;
  }
}

}  // namespace umb
