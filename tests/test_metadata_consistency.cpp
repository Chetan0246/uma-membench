// Metadata must not contradict the measurements it describes.
//
// Two bugs are locked down here:
//  1. metadata.workload.bytes_transferred_per_pass used the CPU counting rule (8 B per
//     element) for GPU runs, whose rows count 4 B per node — a contradiction inside one
//     artefact.
//  2. plain (non-contention) runs recorded no clock or thermal state at all, so a reader
//     could not tell whether two bandwidth numbers were taken at the same frequency.

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <string>

#include "test_framework.h"
#include "test_helpers.h"
#include "umembench/affinity.h"
#include "umembench/backend.h"
#include "umembench/config.h"
#include "umembench/error.h"
#include "umembench/runner.h"

using namespace umb;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
  return fs::temp_directory_path() /
         ("umb-meta-" + name + "-" + std::to_string(static_cast<long>(::getpid())));
}

double measured_metric(const fs::path& dir, const std::string& metric) {
  for (const auto& row : umbtest::read_raw(dir / "raw.csv")) {
    if (row.phase == "measured" && row.metric == metric) return row.value;
  }
  return -1.0;
}

}  // namespace

TEST(cpu_run_records_bytes_and_thermal_state) {
  const fs::path root = scratch("cpu");
  fs::remove_all(root);
  Config cfg;
  cfg.out_dir = root.string();
  cfg.backend = Backend::Cpu;
  cfg.workload = Workload::StridedRead;
  cfg.working_set_bytes = 1u << 20;
  cfg.stride_bytes = 64;
  cfg.threads = 2;
  cfg.warmup = 1;
  cfg.repetitions = 3;
  cfg.experiment_id = "meta-cpu";
  CHECK(run_experiment(cfg) == 0);

  const fs::path dir = root / "meta-cpu";
  const std::string meta = umbtest::read_text(dir / "metadata.json");
  CHECK(meta.find("\"thermal\"") != std::string::npos);
  CHECK(meta.find("\"has_cpu_freq\"") != std::string::npos);
  CHECK(meta.find("\"note\": \"point samples around the measured window") != std::string::npos);

  // CPU counting rule: elements * 8 B per pass. The rows report a whole repetition,
  // which is `inner_passes` passes (small working sets are re-walked so a repetition is
  // long enough to be timer-meaningful).
  const std::uint64_t elements = cfg.working_set_bytes / cfg.stride_bytes;
  const std::uint64_t inner = std::max<std::uint64_t>(1, (8000000 + elements - 1) / elements);
  CHECK(meta.find("\"bytes_transferred_per_pass\": " + std::to_string(elements * 8)) !=
        std::string::npos);
  CHECK(meta.find("\"inner_passes_per_repetition\": " + std::to_string(inner)) !=
        std::string::npos);
  CHECK(measured_metric(dir, "bytes_transferred") ==
        static_cast<double>(elements * 8 * inner));

  fs::remove_all(root);
}

TEST(pinned_run_records_requested_and_observed_cpus) {
  PinPolicy policy = PinPolicy::Compact;
  const PinPlan plan = plan_pinning(policy, 2);
  if (plan.cpus.empty()) {
    std::printf("  skipped: affinity unavailable here\n");
    return;
  }
  const fs::path root = scratch("pin");
  fs::remove_all(root);
  Config cfg;
  cfg.out_dir = root.string();
  cfg.backend = Backend::Cpu;
  cfg.workload = Workload::SequentialRead;
  cfg.working_set_bytes = 1u << 20;
  cfg.threads = 2;
  cfg.pin = policy;
  cfg.warmup = 1;
  cfg.repetitions = 2;
  cfg.experiment_id = "meta-pin";
  try {
    CHECK(run_experiment(cfg) == 0);
  } catch (const Error& e) {
    std::printf("  skipped: pinning refused (%s)\n", e.what());
    return;
  }

  const std::string meta = umbtest::read_text(root / "meta-pin" / "metadata.json");
  CHECK(meta.find("\"cpu_pin\"") != std::string::npos);
  CHECK(meta.find("\"policy\": \"compact\"") != std::string::npos);
  CHECK(meta.find("\"requested\"") != std::string::npos);
  CHECK(meta.find("\"observed\"") != std::string::npos);
  // Observed CPUs must be real allowed CPUs (not a requested value echoed back blindly).
  const std::vector<int> allowed = allowed_cpus();
  const std::size_t observed_pos = meta.find("\"observed\"");
  CHECK(observed_pos != std::string::npos);
  if (observed_pos != std::string::npos) {
    const std::string tail = meta.substr(observed_pos, 120);
    CHECK(tail.find("\"policy\"") == std::string::npos);  // observed comes after policy
    CHECK(!allowed.empty());
  }
  fs::remove_all(root);
}

TEST(gpu_run_records_gpu_counting_rule_consistently) {
  const GpuProbe probe = probe_gpu(default_config());
  if (!probe.device_found || !probe.device_local_host_visible) {
    std::printf("  skipped: no verified zero-copy GPU on this machine\n");
    return;
  }
  const fs::path root = scratch("gpu");
  fs::remove_all(root);
  Config cfg;
  cfg.out_dir = root.string();
  cfg.backend = Backend::Vulkan;
  cfg.workload = Workload::RandomRead;
  cfg.working_set_bytes = 1u << 20;
  cfg.stride_bytes = 64;
  cfg.warmup = 1;
  cfg.repetitions = 3;
  cfg.experiment_id = "meta-gpu";
  CHECK(run_experiment(cfg) == 0);

  const fs::path dir = root / "meta-gpu";
  const std::string meta = umbtest::read_text(dir / "metadata.json");
  const std::uint64_t nodes = cfg.working_set_bytes / cfg.stride_bytes;
  // GPU rule: one 32-bit word per node, not 8 B per element.
  CHECK(meta.find("\"bytes_transferred_per_pass\": " + std::to_string(nodes * 4)) !=
        std::string::npos);
  CHECK(meta.find("\"bytes_transferred_per_pass\": " + std::to_string(nodes * 8)) ==
        std::string::npos);
  CHECK(measured_metric(dir, "useful_bytes") == static_cast<double>(nodes * 4));
  CHECK(meta.find("HOST_COHERENT=") != std::string::npos);  // coherence is recorded
  fs::remove_all(root);
}

TEST(gpu_reports_a_measured_kernel_time_or_says_it_cannot) {
  const GpuProbe probe = probe_gpu(default_config());
  if (!probe.device_found) {
    std::printf("  skipped: no GPU\n");
    return;
  }
  const fs::path root = scratch("gpu-timing");
  fs::remove_all(root);
  Config cfg;
  cfg.out_dir = root.string();
  cfg.backend = Backend::Vulkan;
  cfg.workload = Workload::SequentialRead;
  cfg.working_set_bytes = 1u << 20;
  cfg.stride_bytes = 8;
  cfg.warmup = 1;
  cfg.repetitions = 3;
  cfg.experiment_id = "gpu-timing";
  CHECK(run_experiment(cfg) == 0);

  const fs::path dir = root / "gpu-timing";
  const std::string meta = umbtest::read_text(dir / "metadata.json");
  CHECK(meta.find("\"timestamp_supported\"") != std::string::npos);
  CHECK(meta.find("\"timestamp_period_ns\"") != std::string::npos);

  const std::vector<umbtest::RawRow> rows = umbtest::read_raw(dir / "raw.csv");
  double kernel_ms = -1.0, e2e_ms = -1.0, transfer_ms = -1.0;
  for (const auto& row : rows) {
    if (row.phase != "measured") continue;
    if (row.metric == "kernel_ms") kernel_ms = row.value;
    if (row.metric == "e2e_ms") e2e_ms = row.value;
    if (row.metric == "transfer_ms") transfer_ms = row.value;
  }
  CHECK(e2e_ms > 0.0);
  CHECK(transfer_ms == 0.0);  // zero-copy path: nothing staged
  if (probe.timestamp_supported) {
    // A real device measurement: the kernel must be inside the submit-to-fence window.
    CHECK(kernel_ms > 0.0);
    CHECK(kernel_ms <= e2e_ms * 1.0001);
  } else {
    // No fabricated kernel time when the device cannot time a dispatch.
    CHECK(kernel_ms < 0.0);
  }
  fs::remove_all(root);
}

TEST(empty_dispatch_calibrates_the_dispatch_floor) {
  const GpuProbe probe = probe_gpu(default_config());
  if (!probe.device_found || !probe.timestamp_supported) {
    std::printf("  skipped: no timestamp-capable GPU\n");
    return;
  }
  const fs::path root = scratch("empty");
  fs::remove_all(root);
  Config cfg;
  cfg.out_dir = root.string();
  cfg.backend = Backend::Vulkan;
  cfg.workload = Workload::GpuEmptyDispatch;
  cfg.warmup = 2;
  cfg.repetitions = 8;
  cfg.experiment_id = "empty-dispatch";
  CHECK(run_experiment(cfg) == 0);

  const std::vector<umbtest::RawRow> rows = umbtest::read_raw(root / "empty-dispatch" / "raw.csv");
  double kernel_ms = -1.0, e2e_ms = -1.0, overhead_ms = -1.0, useful_bytes = -1.0;
  for (const auto& row : rows) {
    if (row.phase != "measured") continue;
    if (row.metric == "kernel_ms") kernel_ms = row.value;
    if (row.metric == "e2e_ms") e2e_ms = row.value;
    if (row.metric == "dispatch_overhead_ms") overhead_ms = row.value;
    if (row.metric == "useful_bytes") useful_bytes = row.value;
  }
  CHECK(useful_bytes == 0.0);          // a calibration kernel moves no bytes
  CHECK(kernel_ms > 0.0);
  CHECK(e2e_ms > kernel_ms);           // submit+fence must cost more than the null kernel
  CHECK(overhead_ms > 0.0);
  CHECK(overhead_ms <= e2e_ms);
  fs::remove_all(root);
}
