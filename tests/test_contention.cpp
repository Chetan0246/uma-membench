// Concurrency-specific tests: the gate, the ratio arithmetic, order randomisation,
// the contention config/CLI mapping, and one small end-to-end condition set.

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "test_framework.h"
#include "test_helpers.h"
#include "umembench/cli.h"
#include "umembench/contention.h"
#include "umembench/error.h"
#include "umembench/runner.h"

using namespace umb;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
  return fs::temp_directory_path() /
         ("umb-" + name + "-" + std::to_string(static_cast<long>(::getpid())));
}

}  // namespace

TEST(start_gate_releases_all_waiters_and_reports_skew) {
  StartGate gate(3);
  std::atomic<int> released{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < 3; ++i) {
    threads.emplace_back([&gate, &released] {
      gate.arrive_and_wait();
      released.fetch_add(1);
    });
  }
  for (auto& t : threads) t.join();
  CHECK(released.load() == 3);
  CHECK(gate.arrivals() == 3);
  CHECK(gate.skew_us() >= 0.0);  // measured, not assumed
}

TEST(start_gate_abort_releases_a_single_waiter) {
  // A stream that fails before arriving must not hang its partner forever.
  StartGate gate(2);
  std::atomic<bool> returned{false};
  std::thread waiter([&gate, &returned] {
    gate.arrive_and_wait();  // only one arrival: would block until abort/timeout
    returned.store(true);
  });
  // Give the waiter time to block, then abort.
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(!returned.load());
  gate.abort();
  waiter.join();
  CHECK(returned.load());
  CHECK(gate.aborted());
}

TEST(ratios_for_throughput_streams) {
  // CPU 20 -> 10 GB/s, GPU 2 -> 1 GB/s: both halved, combined 11 vs 22 baseline.
  const ContentionRatios r = compute_ratios(20.0, 10.0, 2.0, 1.0, /*latency=*/false);
  CHECK(r.defined);
  CHECK_NEAR(r.cpu_slowdown, 2.0, 1e-12);
  CHECK_NEAR(r.gpu_slowdown, 2.0, 1e-12);
  CHECK_NEAR(r.combined_effective, 11.0, 1e-12);
  CHECK_NEAR(r.interference_ratio, 0.5, 1e-12);

  // No slowdown at all: interference ratio is exactly 1.
  const ContentionRatios none = compute_ratios(20.0, 20.0, 2.0, 2.0, false);
  CHECK_NEAR(none.cpu_slowdown, 1.0, 1e-12);
  CHECK_NEAR(none.interference_ratio, 1.0, 1e-12);
}

TEST(ratios_for_a_latency_stream) {
  // Latency going 100 -> 150 ns is a 1.5x slowdown, and combined throughput is
  // undefined (you cannot add a latency to a bandwidth).
  const ContentionRatios r = compute_ratios(100.0, 150.0, 2.0, 1.5, /*latency=*/true);
  CHECK(r.cpu_metric_is_latency);
  CHECK_NEAR(r.cpu_slowdown, 1.5, 1e-12);
  CHECK_NEAR(r.gpu_slowdown, 2.0 / 1.5, 1e-12);
  CHECK_NEAR(r.combined_effective, 0.0, 1e-12);
  CHECK_NEAR(r.interference_ratio, 0.0, 1e-12);
}

TEST(ratios_degrade_safely_with_missing_inputs) {
  const ContentionRatios r = compute_ratios(20.0, 10.0, 0.0, 0.0, false);
  CHECK(r.defined);
  CHECK_NEAR(r.cpu_slowdown, 2.0, 1e-12);
  CHECK_NEAR(r.interference_ratio, 0.0, 1e-12);  // needs both baselines

  const ContentionRatios empty = compute_ratios(0.0, 0.0, 0.0, 0.0, false);
  CHECK(!empty.defined);
  CHECK_NEAR(empty.cpu_slowdown, 0.0, 1e-12);
}

TEST(order_is_deterministic_for_a_seed_and_covers_all_modes) {
  const std::vector<std::string> modes{"cpu_only", "gpu_only", "concurrent"};
  const auto a = contention_order(modes, true, 7, 0);
  const auto b = contention_order(modes, true, 7, 0);
  CHECK(a == b);
  CHECK(a.size() == modes.size());
  for (const auto& mode : modes) {
    CHECK(std::find(a.begin(), a.end(), mode) != a.end());
  }
  // Different seed or set index changes the order (with 3 items a collision is
  // possible, so check across a few seeds rather than one).
  bool differs = false;
  for (std::uint64_t seed = 1; seed <= 8 && !differs; ++seed) {
    differs = (contention_order(modes, true, seed, 0) != a);
  }
  CHECK(differs);

  // Fixed order keeps the documented sequence.
  CHECK(contention_order(modes, false, 7, 3) == modes);
}

TEST(contention_config_keys_map_onto_both_streams) {
  ContentionPlan plan;
  apply_contention_kv(plan, "cpu_workload", "random-read");
  apply_contention_kv(plan, "cpu_size", "8MiB");
  apply_contention_kv(plan, "cpu_stride", "64B");
  apply_contention_kv(plan, "gpu_workload", "random-read");
  apply_contention_kv(plan, "gpu_size", "16MiB");
  apply_contention_kv(plan, "threads", "3");
  apply_contention_kv(plan, "warmup", "2");
  apply_contention_kv(plan, "repetitions", "4");
  apply_contention_kv(plan, "sets", "2");
  apply_contention_kv(plan, "cooldown_ms", "250");
  apply_contention_kv(plan, "randomize_order", "false");
  apply_contention_kv(plan, "scenario", "random-vs-random");

  CHECK(plan.cpu.workload == Workload::RandomRead);
  CHECK(plan.cpu.working_set_bytes == 8ull << 20);
  CHECK(plan.gpu.working_set_bytes == 16ull << 20);
  CHECK(plan.cpu.threads == 3);
  CHECK(plan.cpu.warmup == 2);
  CHECK(plan.gpu.warmup == 2);  // shared protocol on both streams
  CHECK(plan.cpu.repetitions == 4);
  CHECK(plan.gpu.repetitions == 4);
  CHECK(plan.sets == 2);
  CHECK(plan.cooldown_ms == 250);
  CHECK(!plan.randomize_order);
  CHECK(plan.scenario == "random-vs-random");

  validate_contention_plan(plan);  // must not throw
  CHECK(plan.cpu.backend == Backend::Cpu);
  CHECK(plan.gpu.backend == Backend::Vulkan);
}

TEST(contention_config_rejects_bad_input) {
  ContentionPlan plan;
  CHECK_THROWS_CODE(apply_contention_kv(plan, "cpu_workload", "quantum-read"), ErrorCode::Config);
  // A known workload name is accepted by the parser; the *backend* refuses GPU
  // workloads it has no kernel for, and the plan warns about it here.
  ContentionPlan unsupported;
  apply_contention_kv(unsupported, "gpu_workload", "sequential-write");
  CHECK(unsupported.gpu.workload == Workload::SequentialWrite);
  validate_contention_plan(unsupported);
  CHECK(!unsupported.gpu.warnings.empty());
  CHECK_THROWS_CODE(apply_contention_kv(plan, "nonsense", "1"), ErrorCode::Config);
  CHECK_THROWS_CODE(apply_contention_kv(plan, "sets", "many"), ErrorCode::Config);

  ContentionPlan bad_sets;
  bad_sets.sets = 0;
  CHECK_THROWS_CODE(validate_contention_plan(bad_sets), ErrorCode::Usage);

  ContentionPlan bad_cooldown;
  bad_cooldown.cooldown_ms = -1;
  CHECK_THROWS_CODE(validate_contention_plan(bad_cooldown), ErrorCode::Usage);
}

TEST(contention_cli_parses_the_documented_form) {
  const CliOptions options = parse_cli({"contention",
                                        "--cpu-workload", "sequential-read",
                                        "--cpu-size", "64MiB",
                                        "--threads", "4",
                                        "--gpu-workload", "random-read",
                                        "--gpu-size-mb", "32",
                                        "--gpu-stride", "64B",
                                        "--repetitions", "5",
                                        "--warmup", "1",
                                        "--sets", "2",
                                        "--cooldown-ms", "100",
                                        "--order-seed", "11",
                                        "--no-randomize-order",
                                        "--scenario", "cli-test"});
  CHECK(options.contention_mode);
  CHECK(options.contention.cpu.workload == Workload::SequentialRead);
  CHECK(options.contention.cpu.working_set_bytes == 64ull << 20);
  CHECK(options.contention.gpu.workload == Workload::RandomRead);
  CHECK(options.contention.gpu.working_set_bytes == 32ull << 20);
  CHECK(options.contention.cpu.threads == 4);
  CHECK(options.contention.sets == 2);
  CHECK(options.contention.cooldown_ms == 100);
  CHECK(options.contention.order_seed == 11);
  CHECK(!options.contention.randomize_order);
  CHECK(options.contention.scenario == "cli-test");
  CHECK(options.contention.include_gpu);

  // --size is the CPU-stream alias in contention mode; --no-gpu must be honoured.
  const CliOptions minimal = parse_cli({"contention", "--cpu-workload", "random-read",
                                        "--no-gpu", "--size", "1MiB", "--repetitions", "3"});
  CHECK(!minimal.contention.include_gpu);
  CHECK(minimal.contention.cpu.working_set_bytes == (1ull << 20));
  CHECK(minimal.contention.cpu.workload == Workload::RandomRead);
}

TEST(contention_cli_rejects_unknown_flags) {
  CHECK_THROWS_CODE(parse_cli({"contention", "--cpu-workload", "sequential-read", "--bogus", "1"}),
                    ErrorCode::Usage);
  CHECK_THROWS_CODE(parse_cli({"contention", "--cpu-size-mb", "0"}), ErrorCode::Usage);
}

TEST(contention_condition_set_runs_and_writes_all_outputs) {
  const fs::path root = scratch("contention");
  fs::remove_all(root);

  ContentionPlan plan;
  plan.cpu.workload = Workload::SequentialRead;
  plan.cpu.working_set_bytes = 32 * 1024;
  plan.cpu.threads = 2;
  plan.cpu.warmup = 1;
  plan.cpu.repetitions = 2;
  plan.gpu.workload = Workload::StridedRead;
  plan.gpu.working_set_bytes = 32 * 1024;
  plan.gpu.stride_bytes = 8;
  plan.gpu.warmup = 1;
  plan.gpu.repetitions = 2;
  plan.out_dir = root.string();
  plan.scenario = "smoke";
  plan.cooldown_ms = 0;
  plan.sets = 1;
  plan.randomize_order = false;  // deterministic for assertions about order_index
  plan.force = true;
  validate_contention_plan(plan);

  CHECK(run_contention(plan) == 0);

  CHECK(fs::exists(root / "contention.json"));
  CHECK(fs::exists(root / "contention-summary.csv"));
  CHECK(fs::exists(root / "contention-ratios.csv"));

  const std::string json = umbtest::read_text(root / "contention.json");
  CHECK(json.find("\"name\": \"uma-membench/contention\"") != std::string::npos);
  CHECK(json.find("\"randomized_order\": false") != std::string::npos);
  // clock_accounting exists only where a concurrent condition does (it needs two
  // baselines); the outlier/association notes are always present.
  CHECK(json.find("Outliers are not removed") != std::string::npos);
  CHECK(json.find("causal attributions") != std::string::npos);

  // The CPU baseline always exists; the GPU conditions exist only if the probe
  // verified a zero-copy device on this machine (which is the point of the rule).
  const fs::path cpu_only = root / "smoke-cpu_only-set0";
  CHECK(fs::exists(cpu_only / "metadata.json"));
  const std::string cpu_meta = umbtest::read_text(cpu_only / "metadata.json");
  CHECK(cpu_meta.find("\"mode\": \"cpu_only\"") != std::string::npos);
  CHECK(cpu_meta.find("\"mechanism\"") != std::string::npos);

  const bool gpu_ran = fs::exists(root / "smoke-gpu_only-set0" / "metadata.json");
  if (gpu_ran) {
    const fs::path concurrent = root / "smoke-concurrent-set0";
    CHECK(fs::exists(concurrent / "metadata.json"));
    const std::vector<umbtest::RawRow> rows = umbtest::read_raw(concurrent / "raw.csv");
    bool saw_cpu = false, saw_gpu = false;
    for (const auto& row : rows) {
      if (row.phase == "measured" && row.metric == "effective_bandwidth_gbps") saw_cpu = true;
      if (row.phase == "measured" && row.metric == "useful_word_bandwidth_gbps") saw_gpu = true;
    }
    CHECK(saw_cpu);
    CHECK(saw_gpu);

    const std::string concurrent_meta = umbtest::read_text(concurrent / "metadata.json");
    CHECK(concurrent_meta.find("\"mode\": \"concurrent\"") != std::string::npos);
    CHECK(concurrent_meta.find("\"streams\": 2") != std::string::npos);
    CHECK(concurrent_meta.find("\"measured_skew_us\"") != std::string::npos);
    CHECK(concurrent_meta.find("\"cpu_clock_ratio\"") == std::string::npos);  // only in the report
    CHECK(concurrent_meta.find("\"samples\":") != std::string::npos);         // clock sampler ran

    const std::string ratios = umbtest::read_text(root / "contention-ratios.csv");
    CHECK(umbtest::count_lines(ratios) == 2);  // header + one set
    CHECK(ratios.find("cpu_unexplained_slowdown") != std::string::npos);
    CHECK(ratios.find("clock_samples") != std::string::npos);
    CHECK(json.find("clock_accounting") != std::string::npos);
  } else {
    // No GPU: the run must still have produced a usable CPU-only report, and must
    // not have invented GPU numbers.
    const std::string ratios = umbtest::read_text(root / "contention-ratios.csv");
    CHECK(umbtest::count_lines(ratios) == 1);  // header only: no concurrent condition
    CHECK(json.find("\"device_found\": false") != std::string::npos);
  }

  fs::remove_all(root);
}

TEST(contention_refuses_to_overwrite_without_force) {
  const fs::path root = scratch("contention-force");
  fs::remove_all(root);

  ContentionPlan plan;
  plan.cpu.workload = Workload::SequentialRead;
  plan.cpu.working_set_bytes = 16 * 1024;
  plan.cpu.warmup = 0;
  plan.cpu.repetitions = 2;
  plan.gpu.workload = Workload::StridedRead;
  plan.gpu.repetitions = 2;
  plan.out_dir = root.string();
  plan.scenario = "dup";
  plan.cooldown_ms = 0;
  plan.include_gpu = false;

  CHECK(run_contention(plan) == 0);
  CHECK_THROWS_CODE(run_contention(plan), ErrorCode::Config);
  plan.force = true;
  CHECK(run_contention(plan) == 0);

  fs::remove_all(root);
}
