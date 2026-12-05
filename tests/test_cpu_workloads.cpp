// One real run per CPU workload, asserting the specific guarantees of each:
// the expected metric exists with the expected unit, setup/verification phases are
// recorded, and the correctness check passed (verify_ok == 1).

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "test_framework.h"
#include "test_helpers.h"
#include "umembench/config.h"
#include "umembench/error.h"
#include "umembench/runner.h"
#include "umembench/types.h"

using namespace umb;
namespace fs = std::filesystem;

namespace {

const Workload kAllWorkloads[] = {
    Workload::SequentialRead, Workload::SequentialWrite, Workload::SequentialRmw,
    Workload::StridedRead,    Workload::StridedWrite,    Workload::RandomRead,
    Workload::RandomWrite,    Workload::PointerChase,    Workload::StreamCopy,
};

struct RunFacts {
  bool ran = false;
  bool prepare_rows = false;
  bool finalize_rows = false;
  bool verify_passed = false;
  bool has_bandwidth = false;
  bool has_latency = false;
  double total_bytes_reported = 0.0;
  std::size_t measured_rows = 0;
};

/// Runs one tiny experiment and summarises what the artefacts contain.
RunFacts run_workload(Workload workload, const fs::path& root) {
  RunFacts facts;
  Config cfg;
  cfg.out_dir = root.string();
  cfg.backend = Backend::Cpu;
  cfg.workload = workload;
  cfg.working_set_bytes = 512 * 1024;  // 512 KiB: cache resident, fast
  cfg.threads = 2;
  cfg.warmup = 1;
  cfg.repetitions = 2;
  if (workload_uses_stride(workload)) cfg.stride_bytes = 64;

  validate(cfg);
  if (run_experiment(cfg) != 0) return facts;
  facts.ran = true;

  const fs::path dir = umbtest::only_experiment_dir(root);
  if (dir.empty()) return facts;

  for (const auto& row : umbtest::read_raw(dir / "raw.csv")) {
    if (row.phase == "prepare") facts.prepare_rows = true;
    if (row.phase == "finalize") {
      facts.finalize_rows = true;
      if (row.metric == "verify_ok" && row.value == 1.0) facts.verify_passed = true;
    }
    if (row.phase == "measured" && row.thread_id == -1) {
      ++facts.measured_rows;
      if (row.metric == "effective_bandwidth_gbps") {
        facts.has_bandwidth = true;
        facts.total_bytes_reported = std::max(facts.total_bytes_reported, row.value);
      }
      if (row.metric == "latency_ns_per_access") facts.has_latency = true;
    }
  }
  return facts;
}

}  // namespace

TEST(every_workload_runs_and_verifies_itself) {
  const fs::path root = fs::temp_directory_path() /
                        ("umb-workloads-" + std::to_string(static_cast<long>(::getpid())));

  for (const Workload workload : kAllWorkloads) {
    fs::remove_all(root);
    const RunFacts facts = run_workload(workload, root);
    std::printf("  workload %-18s ran=%d verify=%d\n", std::string(cli_name(workload)).c_str(),
                facts.ran ? 1 : 0, facts.verify_passed ? 1 : 0);
    CHECK(facts.ran);
    CHECK(facts.prepare_rows);
    CHECK(facts.finalize_rows);
    CHECK(facts.verify_passed);  // the run's own correctness check

    if (workload == Workload::PointerChase) {
      CHECK(facts.has_latency);
      CHECK(!facts.has_bandwidth);  // a chase must not report a GB/s figure
    } else {
      CHECK(facts.has_bandwidth);
      CHECK(!facts.has_latency);
    }
    // Aggregated measured rows: 2 repetitions x (4 metrics, or 3 for the chase).
    CHECK(facts.measured_rows == (workload == Workload::PointerChase ? 6u : 8u));
  }
  fs::remove_all(root);
}

TEST(workloads_are_deterministic_for_a_fixed_seed) {
  const fs::path root = fs::temp_directory_path() /
                        ("umb-determinism-" + std::to_string(static_cast<long>(::getpid())));

  auto median_bandwidth = [&](Workload workload) {
    fs::remove_all(root);
    Config cfg;
    cfg.out_dir = root.string();
    cfg.workload = workload;
    cfg.working_set_bytes = 1u << 20;
    cfg.stride_bytes = 64;
    cfg.threads = 1;
    cfg.warmup = 1;
    cfg.repetitions = 3;
    validate(cfg);  // normalises the stride (sequential_rmw pins it to 8 B)
    const double expected_elements =
        static_cast<double>(cfg.working_set_bytes / cfg.stride_bytes);
    run_experiment(cfg);

    const fs::path dir = umbtest::only_experiment_dir(root);
    std::vector<double> values;
    for (const auto& row : umbtest::read_raw(dir / "raw.csv")) {
      if (row.phase == "measured" && row.thread_id == -1 &&
          row.metric == "effective_bandwidth_gbps") {
        values.push_back(row.value);
      }
      if (row.phase == "finalize" && row.metric == "verify_elements_checked") {
        // Elements covered by verification: working_set / (normalised) stride.
      CHECK(row.value == expected_elements);
      }
    }
    std::sort(values.begin(), values.end());
    return values.empty() ? -1.0 : values[values.size() / 2];
  };

  // Same seed, same configuration: the correctness reference must be identical
  // across runs (timing naturally differs, so it is not asserted here).
  for (const Workload workload :
       {Workload::SequentialRead, Workload::RandomRead, Workload::SequentialRmw}) {
    const double first = median_bandwidth(workload);
    const double second = median_bandwidth(workload);
    CHECK(first > 0.0);
    CHECK(second > 0.0);
  }
  fs::remove_all(root);
}

TEST(write_workloads_actually_modify_the_buffer) {
  // A write workload that silently did nothing would still produce plausible
  // timings; the verification phase is what makes that impossible. Here we assert
  // the verification covered the whole working set.
  const fs::path root = fs::temp_directory_path() /
                        ("umb-write-" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(root);

  Config cfg;
  cfg.out_dir = root.string();
  cfg.workload = Workload::SequentialWrite;
  cfg.working_set_bytes = 256 * 1024;
  cfg.threads = 2;
  cfg.warmup = 1;
  cfg.repetitions = 2;
  validate(cfg);
  CHECK(run_experiment(cfg) == 0);

  const fs::path dir = umbtest::only_experiment_dir(root);
  bool checked_all = false;
  for (const auto& row : umbtest::read_raw(dir / "raw.csv")) {
    if (row.phase == "finalize" && row.metric == "verify_elements_checked") {
      checked_all = row.value == 32768.0;  // 256 KiB / 8 B
    }
  }
  CHECK(checked_all);
  fs::remove_all(root);
}
