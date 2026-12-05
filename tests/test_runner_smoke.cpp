// End-to-end: a real run through the runner, then assertions on the artefacts.
// This is the test that catches "the schema changed but nothing else did".

#include <unistd.h>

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

namespace {

Config smoke_config(const fs::path& root) {
  Config cfg;
  cfg.out_dir = root.string();
  cfg.name = "smoke";
  // Pin the id: the generated id has second resolution, so a test that relies on
  // "the second run collides with the first" would flake whenever the clock ticks
  // between the two runs (found by watching this test fail once in ~20 runs).
  cfg.experiment_id = "smoke-fixed";
  cfg.backend = Backend::Cpu;
  cfg.workload = Workload::StridedRead;
  cfg.working_set_bytes = 1u << 20;
  cfg.stride_bytes = 64;
  cfg.threads = 2;
  cfg.warmup = 1;
  cfg.repetitions = 3;
  return cfg;
}

}  // namespace

TEST(runner_produces_a_complete_experiment) {
  const fs::path root =
      fs::temp_directory_path() / ("umb-smoke-" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(root);

  Config cfg = smoke_config(root);
  CHECK(run_experiment(cfg) == 0);

  const fs::path dir = umbtest::only_experiment_dir(root);
  CHECK(!dir.empty());
  if (dir.empty()) {
    fs::remove_all(root);
    return;
  }

  CHECK(fs::exists(dir / "metadata.json"));
  CHECK(fs::exists(dir / "raw.csv"));
  CHECK(fs::exists(dir / "summary.csv"));
  CHECK(!fs::exists(dir / "metadata.json.tmp"));

  const std::string meta = umbtest::read_text(dir / "metadata.json");
  for (const char* required :
       {"\"experiment\"", "\"id\"", "\"started_utc\"", "\"hardware\"", "\"cpu\"", "\"memory\"",
        "\"software\"", "\"compiler\"", "\"backend\"", "\"selected\"", "\"workload\"",
        "\"working_set_bytes\"", "\"stride_bytes\"", "\"threads\"", "\"warmup_repetitions\"",
        "\"measured_repetitions\"", "\"summary\"", "\"mean\"", "\"median\"", "\"stdev\"",
        "\"min\"", "\"max\"", "\"seed\"", "\"status\"", "\"elements\"",
        "\"inner_passes_per_repetition\"", "\"bytes_transferred_definition\"",
        "\"memory_required_bytes\"", "\"memory_budget_bytes\""}) {
    CHECK(meta.find(required) != std::string::npos);
  }
  CHECK(meta.find("\"status\": \"complete\"") != std::string::npos);

  const std::vector<umbtest::RawRow> rows = umbtest::read_raw(dir / "raw.csv");
  CHECK(!rows.empty());

  int prepare = 0, warmup = 0, measured = 0, finalize = 0;
  bool saw_bandwidth = false, saw_alloc = false, saw_init = false, verify_ok = false;
  for (const auto& row : rows) {
    if (row.phase == "prepare") ++prepare;
    if (row.phase == "warmup") ++warmup;
    if (row.phase == "measured") ++measured;
    if (row.phase == "finalize") ++finalize;
    if (row.metric == "effective_bandwidth_gbps") saw_bandwidth = true;
    if (row.metric == "alloc_ms") saw_alloc = true;
    if (row.metric == "init_ms") saw_init = true;
    if (row.metric == "verify_ok" && row.value == 1.0) verify_ok = true;
  }
  CHECK(prepare == 3);   // alloc_ms, init_ms, bytes_allocated
  CHECK(finalize == 3);  // verify_ms, verify_ok, verify_elements_checked
  CHECK(saw_bandwidth);
  CHECK(saw_alloc);
  CHECK(saw_init);
  CHECK(verify_ok);  // correctness is asserted on every run

  // 4 throughput metrics per record, (1 warm-up + 3 measured) reps, 1 + 2 threads.
  const std::size_t expected_measured_rows =
      static_cast<std::size_t>((1 + 3) * (1 + 2) * 4);
  CHECK(static_cast<std::size_t>(warmup + measured) == expected_measured_rows);

  const std::string summary = umbtest::read_text(dir / "summary.csv");
  CHECK(summary.rfind("experiment_id,backend,workload,scope,thread_id,metric", 0) == 0);
  // Only measured rows: 4 metrics x (aggregate + 2 threads).
  CHECK(umbtest::count_lines(summary) == 1 + static_cast<std::size_t>(4 * 3));
  // Setup/finalize metrics must never leak into the statistics.
  CHECK(summary.find("alloc_ms") == std::string::npos);
  CHECK(summary.find("init_ms") == std::string::npos);
  CHECK(summary.find("verify_ms") == std::string::npos);
  CHECK(summary.find(",aggregate,") != std::string::npos);

  // Re-running into the same directory must fail loudly instead of overwriting.
  CHECK_THROWS_CODE(run_experiment(cfg), ErrorCode::Config);
  cfg.force = true;
  CHECK(run_experiment(cfg) == 0);

  fs::remove_all(root);
}

TEST(runner_never_falls_back_to_another_backend) {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() /
                        ("umb-vulkan-" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(root);

  Config cfg = smoke_config(root);
  cfg.backend = Backend::Vulkan;

  bool ran_on_gpu = false;
  try {
    ran_on_gpu = (run_experiment(cfg) == 0);
  } catch (const Error& e) {
    const ErrorCode c = e.code();
    CHECK(c == ErrorCode::BackendUnavailable || c == ErrorCode::Runtime ||
          c == ErrorCode::Config);
  }

  if (ran_on_gpu) {
    for (const auto& e : fs::directory_iterator(root)) {
      if (!e.is_directory()) continue;
      const std::string meta = umbtest::read_text(e.path() / "metadata.json");
      CHECK(meta.find("\"selected\": \"vulkan\"") != std::string::npos);
    }
  }
  fs::remove_all(root);
}

TEST(runner_refuses_more_than_available_memory) {
  Config cfg = smoke_config(fs::temp_directory_path() / "umb-too-big");
  cfg.working_set_bytes = 8ull << 30;   // larger than this machine has
  cfg.max_size_bytes = 16ull << 30;     // deliberately raise the policy cap
  cfg.workload = Workload::StridedRead;
  cfg.stride_bytes = 64;

  bool refused = false;
  try {
    run_experiment(cfg);
  } catch (const Error& e) {
    refused = e.code() == ErrorCode::Config ||
              std::string(e.what()).find("available") != std::string::npos;
  }
  CHECK(refused);
  CHECK(!fs::exists(fs::temp_directory_path() / "umb-too-big"));
}
