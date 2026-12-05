// Working-set sweep: preset generation and the sweep-summary artefact.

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

using namespace umb;
namespace fs = std::filesystem;

TEST(cache_preset_sizes_come_from_discovery_and_fit_the_budget) {
  const std::uint64_t budget = 2ull << 30;
  const std::vector<std::uint64_t> sizes = sweep_preset_sizes("caches", 64, budget);

  CHECK(!sizes.empty());
  CHECK(std::is_sorted(sizes.begin(), sizes.end()));
  for (const std::uint64_t size : sizes) {
    CHECK(size % 64 == 0);      // multiple of the stride
    CHECK(size >= 4096);
    CHECK(size <= budget);
  }
  // Sorted and unique by construction.
  for (std::size_t i = 1; i < sizes.size(); ++i) CHECK(sizes[i - 1] != sizes[i]);

  // A tight budget must shrink the list rather than exceed it.
  const std::vector<std::uint64_t> small = sweep_preset_sizes("caches", 64, 64 * 1024);
  CHECK(!small.empty());
  for (const std::uint64_t size : small) CHECK(size <= 64 * 1024);

  CHECK_THROWS_CODE(sweep_preset_sizes("nonsense", 64, budget), ErrorCode::Usage);
}

TEST(sweep_writes_one_row_per_experiment) {
  const fs::path root = fs::temp_directory_path() /
                        ("umb-sweep-" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(root);

  Config base;
  base.out_dir = root.string();
  base.workload = Workload::StridedRead;
  base.working_set_bytes = 64 * 1024;
  base.stride_bytes = 64;
  base.threads = 2;
  base.warmup = 1;
  base.repetitions = 2;
  base.experiment_id = "sweep-test";

  const std::vector<std::uint64_t> sizes{32 * 1024, 64 * 1024};
  CHECK(run_sweep(base, sizes, false) == 0);

  const fs::path summary = root / "sweep-summary.csv";
  CHECK(fs::exists(summary));
  const std::string text = umbtest::read_text(summary);
  CHECK(text.rfind("experiment_id,workload,working_set_bytes,stride_bytes,threads,metric", 0) == 0);
  CHECK(umbtest::count_lines(text) == 1 + sizes.size());

  // Each sweep row names its own experiment directory, and that directory is complete.
  std::size_t directories = 0;
  for (const auto& entry : fs::directory_iterator(root)) {
    if (entry.is_directory()) {
      ++directories;
      CHECK(fs::exists(entry.path() / "metadata.json"));
    }
  }
  CHECK(directories == sizes.size());

  // An explicit size list that does not fit the budget must fail, not skip.
  Config too_big = base;
  too_big.max_size_bytes = 1ull << 20;
  too_big.experiment_id = "sweep-too-big";
  bool refused = false;
  try {
    run_sweep(too_big, {2ull << 20}, false);
  } catch (const Error& e) {
    refused = e.code() == ErrorCode::Config;
  }
  CHECK(refused);

  // Presets skip over-budget sizes instead (they are machine-derived, not chosen).
  CHECK(run_sweep(too_big, {2ull << 20, 512 * 1024}, true) == 0);

  fs::remove_all(root);
}

TEST(sweep_rejects_an_empty_size_list) {
  Config base;
  CHECK_THROWS_CODE(run_sweep(base, {}, false), ErrorCode::Usage);
}
