#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "umembench/affinity.h"
#include "umembench/config.h"
#include "umembench/hardware.h"
#include "umembench/types.h"

namespace umb {

struct BackendStatus {
  bool available = false;
  std::string detail;  // why unavailable, or how the device was selected
};

/// Everything a backend is allowed to know. No global state: a backend is
/// constructible, queryable and runnable without touching the filesystem.
struct RunSpec {
  const Config* cfg = nullptr;
  const HardwareSnapshot* hw = nullptr;
  int threads = 1;                  // already resolved from Config::threads
  std::vector<std::string>* notes = nullptr;  // backend appends run observations

  // Out-parameter: how many passes over the working set make up one repetition.
  // Small working sets need several passes so a repetition is timer-meaningful;
  // the value is recorded in metadata so bytes/repetition stay interpretable.
  std::uint64_t* inner_passes = nullptr;

  /// Concurrency rendezvous points. Both are `nullptr` for single-stream runs, which
  /// is why a baseline and its concurrent counterpart execute the identical loop —
  /// only these callbacks differ. Backends must call each at most once, never inside
  /// a timed region.
  ///
  /// `gate_warmup` fires before the first repetition (i.e. before warm-up). It exists
  /// because backend setup costs differ by orders of magnitude here: GPU pipeline
  /// creation plus a 64 MiB zero-copy fill takes ~1 s, so without this point the CPU
  /// stream would sit idle that long *after* its warm-up and enter the measured
  /// window on a cooled-down core — a harness artefact indistinguishable from
  /// interference. Waiting before warm-up keeps the CPU hot and aligned.
  ///
  /// `gate_measured` fires after warm-up and before the first measured repetition, so
  /// both streams' measured windows start together. The residual spread is recorded.
  std::function<void()>* gate_warmup = nullptr;
  std::function<void()>* gate_measured = nullptr;

  /// Out-parameter: GPU capability details discovered by the run (memory mode, memory
  /// type flags, heap index, timestamp support). The runner seeds this with its own
  /// probe, so a backend only has to overwrite what it learned.
  GpuProbe* gpu = nullptr;

  /// Out-parameter: where the worker threads actually ran. A backend must fill this when
  /// affinity was requested, so the metadata can show requested vs observed CPUs.
  PinReport* pin = nullptr;
};

/// Sink for raw rows. Called from the runner's thread only, in emission order.
using EmitFn = std::function<void(const RunRecord&)>;

class IBackend {
 public:
  virtual ~IBackend() = default;

  virtual Backend kind() const = 0;

  /// Runtime capability, evaluated on this machine right now. Must not assume any
  /// hardware: GPU backends enumerate, CPU backend reports the reason it is always
  /// usable (or the reason it is not).
  virtual BackendStatus status() const = 0;

  /// Executes warm-up + measured repetitions, emitting one RunRecord per
  /// (repetition, thread) plus one aggregate record (thread_id == -1) for
  /// multi-threaded workloads. Throws umb::Error on setup/run failure.
  virtual void run(const RunSpec& spec, const EmitFn& emit) = 0;
};

/// Factory. Always returns a non-null backend, including for Backend::Vulkan in a
/// CPU-only build (that instance reports available=false and never dispatches).
/// `cfg` is needed because backend availability depends on run-time policy
/// (e.g. whether a software Vulkan device may be selected).
std::unique_ptr<IBackend> make_backend(Backend kind, const Config& cfg);

/// Probes the GPU backend's runtime availability for metadata purposes.
/// Safe and cheap to call even when no GPU exists.
GpuProbe probe_gpu(const Config& cfg);

}  // namespace umb
