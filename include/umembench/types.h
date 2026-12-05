#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace umb {

/// Which execution backend a run used. `Auto` is a request, never a result.
enum class Backend { Auto, Cpu, Vulkan };

/// Implemented workloads. Adding one means adding a case to a backend's dispatch,
/// a transfer definition (below) and a row in docs/result_schema.md.
///
/// Naming rule that keeps the set unambiguous:
///   * `sequential_*` always walk the buffer with an 8-byte (element-sized) stride.
///   * `strided_*`    walk with a configurable stride (default 64 B = one cache line).
///   * `random_*`     visit every slot exactly once, in seeded pseudo-random order.
///   * `pointer_chase` is a dependent-load latency probe, not a bandwidth workload.
enum class Workload {
  SequentialRead,
  SequentialWrite,
  SequentialRmw,
  StridedRead,
  StridedWrite,
  RandomRead,
  RandomWrite,
  PointerChase,
  StreamCopy,  // kept from M0: read src + write dst, useful as a copy baseline

  // KV-shaped operations (see docs/kv_workload_model.md). They are driven by the
  // `kv` subcommand with a KvSpec, not by the generic memory-workload flags; the
  // generic columns still carry meaning (`working_set_bytes` = KV pool size,
  // `stride_bytes` = bytes per KV block).
  KvFullBlockScan,
  KvBlockScoring,
  KvTopKSelection,
  KvGatherBlocks,
  KvCopyCompact,
  KvQuantDequant,
  KvMetadataTraversal,

  /// One-workgroup no-op dispatch. Exists to calibrate the minimum dispatch cost
  /// (`T_dispatch_min`); it moves no bytes and reports no bandwidth. Vulkan only.
  GpuEmptyDispatch,
};

/// True for the KV-shaped operations (a different parameter space than stride/latency).
bool is_kv_workload(Workload w);

/// How the GPU gets its data (M5.2).
enum class GpuMemoryMode {
  ZeroCopy,  // host-visible | device-local mapping: no copies at all (UMA)
  Staged,    // device-local buffer + explicit H2D/D2H copies through a host staging buffer
};

std::string_view to_string(GpuMemoryMode mode);
bool parse_gpu_memory(std::string_view text, GpuMemoryMode& out);

/// Access pattern over the working set.
enum class Pattern { Sequential, Stride, Random };

/// Lifecycle of a row. Only `Measured` rows feed the statistics; `Prepare` and
/// `Finalize` rows record setup/verification cost so it is visible but not mixed
/// into the timed numbers.
enum class Phase { Prepare, Warmup, Measured, Finalize };

std::string_view to_string(Backend v);
std::string_view to_string(Workload v);
std::string_view to_string(Pattern v);
std::string_view to_string(Phase v);

/// CLI spelling, e.g. "sequential-read" (dashes are conventional in CLI flags).
std::string_view cli_name(Workload v);

bool parse_backend(std::string_view s, Backend& out);
bool parse_workload(std::string_view s, Workload& out);
bool parse_pattern(std::string_view s, Pattern& out);

/// True for workloads whose stride is user-configurable (everything except the
/// sequential_* family, which is defined as element-stride).
bool workload_uses_stride(Workload w);

/// True when the workload reads the working set (used for read verification).
bool workload_is_read(Workload w);

/// True when the workload writes the working set (used for write verification).
bool workload_is_write(Workload w);

/// True when the visit order is a seeded permutation rather than linear.
bool workload_is_random(Workload w);

/// The pattern implied by the workload; the single source of truth for `pattern`.
Pattern implied_pattern(Workload w);

/// Exact definition of the bytes counted for throughput, as a single sentence.
/// This string is stored in metadata.json so a result explains itself.
std::string transfer_definition(Workload w);

/// Transfer definition for a specific backend. The GPU kernel reads one 32-bit word per
/// node, so its counted bytes differ from the CPU rule and must be described separately.
std::string transfer_definition_for(Workload w, Backend b);

/// Bytes counted as transferred for one full pass: `elements * access_width`, where
/// elements = working_set / stride. The stride therefore matters: at 64 B stride
/// only 8 of every 64 bytes are counted, which is exactly why the reported number
/// is *effective* (useful-byte) bandwidth and never labelled DRAM bandwidth.
std::uint64_t counted_bytes_per_pass(Workload w, std::uint64_t working_set_bytes,
                                     std::uint64_t stride_bytes);

/// Access width in bytes used by the counting rule above (8 B for every workload).
constexpr std::uint64_t kAccessWidthBytes = 8;

/// One scalar number produced by a backend for one repetition.
/// Kept unit-carrying so the CSV never needs out-of-band documentation.
struct Measurement {
  std::string metric;  // e.g. "effective_bandwidth_gbps", "latency_ns_per_access"
  double value = 0.0;
  std::string unit;  // e.g. "GB/s", "ns"
};

/// One raw row. `thread_id == -1` is the cross-thread aggregate for that repetition.
/// `backend` is per-row (not per-run) so a single csv can hold both streams of a
/// concurrent CPU+GPU experiment without ambiguity.
struct RunRecord {
  int run_index = 0;
  int thread_id = -1;
  Phase phase = Phase::Measured;
  Backend backend = Backend::Cpu;
  std::vector<Measurement> metrics;
};

}  // namespace umb
