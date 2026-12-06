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
#include "umembench/version.h"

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

// ---------------------------------------------------------------------------
// M6: a KV operation as the primary stream against a sustained memory aggressor
// ---------------------------------------------------------------------------
namespace {

/// Smallest KV geometry that still exercises the real kernels and the reference check.
kv::Spec tiny_kv_spec(kv::Op op) {
  kv::Spec spec;
  spec.op = op;
  spec.geometry.tokens = 128;
  spec.geometry.layers = 2;
  spec.geometry.kv_heads = 2;
  spec.geometry.head_dim = 32;
  spec.geometry.block_tokens = 16;
  spec.geometry.dtype = kv::DType::Fp16;
  spec.selectivity = 0.25;
  spec.threads = 2;
  spec.warmup = 1;
  spec.repetitions = 2;
  spec.seed = 7;
  return spec;
}

ContentionPlan tiny_kv_plan(const fs::path& root, kv::Op op) {
  ContentionPlan plan;
  plan.cpu.workload = Workload::SequentialRead;
  plan.cpu.working_set_bytes = 64ull << 20;  // in range for a GPU aggressor
  plan.cpu.threads = 4;
  plan.cpu.warmup = 1;
  plan.cpu.repetitions = 2;
  plan.gpu.workload = Workload::RandomRead;
  plan.gpu.working_set_bytes = 64ull << 20;
  plan.gpu.stride_bytes = 8;
  plan.gpu.warmup = 1;
  plan.gpu.repetitions = 2;
  plan.out_dir = root.string();
  plan.scenario = "kv-smoke";
  plan.cooldown_ms = 0;
  plan.sets = 3;             // required in KV mode
  plan.randomize_order = false;
  plan.force = true;
  plan.include_gpu = false;  // primary_only only: the test must pass without a GPU too
  plan.kv.enabled = true;
  plan.kv.spec = tiny_kv_spec(op);
  plan.kv.spec.backend = Backend::Cpu;
  return plan;
}

}  // namespace

TEST(kv_contention_config_maps_the_primary_stream) {
  ContentionPlan plan;
  apply_contention_kv(plan, "kv_op", "gather");
  apply_contention_kv(plan, "kv_backend", "vulkan");
  apply_contention_kv(plan, "kv_tokens", "1024");
  apply_contention_kv(plan, "kv_selectivity", "0.05");
  apply_contention_kv(plan, "fp16_conv", "scalar");
  apply_contention_kv(plan, "gpu_memory", "staged");
  apply_contention_kv(plan, "vulkan_device", "0");
  apply_contention_kv(plan, "cpu_workload", "random-read");
  apply_contention_kv(plan, "cpu_size", "256MiB");
  apply_contention_kv(plan, "threads", "8");
  apply_contention_kv(plan, "pin", "physical");
  apply_contention_kv(plan, "sets", "3");
  apply_contention_kv(plan, "gpu_size", "64MiB");

  CHECK(plan.kv.enabled);
  CHECK(plan.kv.spec.op == kv::Op::GatherBlocks);
  CHECK(plan.kv.spec.backend == Backend::Vulkan);
  CHECK(plan.kv.spec.geometry.tokens == 1024);
  CHECK(plan.kv.spec.selectivity == 0.05);
  CHECK(plan.kv.spec.fp16_conv == kv::Fp16Conv::Scalar);
  CHECK(plan.kv.spec.gpu_memory == GpuMemoryMode::Staged);
  CHECK(plan.kv.spec.vulkan_device_index == 0);
  CHECK(plan.gpu.vulkan_device_index == 0);  // the aggressor honours the same device
  CHECK(plan.cpu.workload == Workload::RandomRead);
  CHECK(plan.cpu.threads == 8);

  // KV on the GPU: the CPU aggressor is the opposite stream. A build without Vulkan
  // must reject the plan instead of pretending the stream ran.
  if (build::kHaveVulkan) {
    validate_contention_plan(plan);
    CHECK(plan.cpu.backend == Backend::Cpu);
    CHECK(plan.gpu.backend == Backend::Vulkan);
  } else {
    CHECK_THROWS_CODE(validate_contention_plan(plan), ErrorCode::BackendUnavailable);
  }
}

TEST(kv_contention_rejects_an_invalid_setup) {
  // Op without a GPU kernel cannot be a GPU primary stream (a binary without Vulkan
  // rejects every GPU KV stream, with a different error code).
  ContentionPlan gpu_topk = tiny_kv_plan(fs::temp_directory_path(), kv::Op::TopKSelection);
  gpu_topk.kv.spec.backend = Backend::Vulkan;
  CHECK_THROWS_CODE(validate_contention_plan(gpu_topk),
                    build::kHaveVulkan ? ErrorCode::Config : ErrorCode::BackendUnavailable);

  // Reference verification cannot be switched off for a contention run.
  ContentionPlan unverified = tiny_kv_plan(fs::temp_directory_path(), kv::Op::FullBlockScan);
  unverified.kv.spec.validate = false;
  CHECK_THROWS_CODE(validate_contention_plan(unverified), ErrorCode::Config);

  // Fewer than 3 sets makes ordering effects unmeasurable.
  ContentionPlan two_sets = tiny_kv_plan(fs::temp_directory_path(), kv::Op::FullBlockScan);
  two_sets.sets = 2;
  CHECK_THROWS_CODE(validate_contention_plan(two_sets), ErrorCode::Usage);

  // The aggressor must be a sustained sequential or random read.
  ContentionPlan bad_pattern = tiny_kv_plan(fs::temp_directory_path(), kv::Op::FullBlockScan);
  bad_pattern.gpu.workload = Workload::PointerChase;
  CHECK_THROWS_CODE(validate_contention_plan(bad_pattern), ErrorCode::Config);

  // ... sized so it cannot stay cache-resident.
  ContentionPlan too_small = tiny_kv_plan(fs::temp_directory_path(), kv::Op::FullBlockScan);
  too_small.gpu.working_set_bytes = 1ull << 20;
  CHECK_THROWS_CODE(validate_contention_plan(too_small), ErrorCode::Config);

  // A CPU aggressor must be 4 or 8 threads, and a GPU-primary plan needs one.
  if (build::kHaveVulkan) {
    ContentionPlan cpu_threads = tiny_kv_plan(fs::temp_directory_path(), kv::Op::FullBlockScan);
    cpu_threads.kv.spec.backend = Backend::Vulkan;
    cpu_threads.cpu.threads = 2;
    CHECK_THROWS_CODE(validate_contention_plan(cpu_threads), ErrorCode::Config);
  }

  // Unknown keys still name the valid ones.
  ContentionPlan plan;
  CHECK_THROWS_CODE(apply_contention_kv(plan, "kv_bogus", "1"), ErrorCode::Config);
  CHECK_THROWS_CODE(apply_contention_kv(plan, "kv_selectivity", "2"), ErrorCode::Config);
}

TEST(kv_contention_clock_decomposition_is_first_order) {
  const ClockDecomposition unchanged = decompose_slowdown(2.0, 3200.0, 3200.0);
  CHECK(unchanged.clock_ratio == 1.0);
  CHECK(unchanged.expected_slowdown == 1.0);
  CHECK(unchanged.unexplained_slowdown == 2.0);  // nothing explained by the clock

  const ClockDecomposition half_clock = decompose_slowdown(2.0, 3200.0, 1600.0);
  CHECK(half_clock.clock_ratio == 0.5);
  CHECK(half_clock.expected_slowdown == 2.0);
  CHECK(half_clock.unexplained_slowdown == 1.0);  // fully explained by the clock

  // Missing clock samples must not invent an explanation.
  const ClockDecomposition no_clock = decompose_slowdown(2.0, 0.0, 1600.0);
  CHECK(no_clock.clock_ratio == 0.0);
  CHECK(no_clock.expected_slowdown == 0.0);
  CHECK(no_clock.unexplained_slowdown == 0.0);
}

TEST(kv_contention_verification_failure_keeps_exit_code_5) {
  const Error failure = kv_stream_failure("scan fold 0x1 != reference 0x2", ErrorCode::Verification);
  CHECK(failure.code() == ErrorCode::Verification);
  CHECK(exit_code_of(failure.code()) == 5);
  CHECK(std::string(failure.what()).find("0x1 != reference 0x2") != std::string::npos);
}

TEST(kv_contention_runs_the_primary_stream_and_serialises_the_schema) {
  const fs::path root = scratch("kv-contention");
  fs::remove_all(root);

  ContentionPlan plan = tiny_kv_plan(root, kv::Op::FullBlockScan);
  validate_contention_plan(plan);
  CHECK(run_contention(plan) == 0);

  CHECK(fs::exists(root / "contention.json"));
  const std::string json = umbtest::read_text(root / "contention.json");
  CHECK(json.find("\"version\": \"1.1\"") != std::string::npos);
  CHECK(json.find("\"role\": \"kv-operation\"") != std::string::npos);
  CHECK(json.find("\"primary\": \"cpu-kv:scan\"") != std::string::npos);
  CHECK(json.find("\"primary_metric\": \"effective_bandwidth_gbps\"") != std::string::npos);
  CHECK(json.find("\"reference_verification\"") != std::string::npos);
  CHECK(json.find("\"op\": \"scan\"") != std::string::npos);

  // No aggressor was available (include_gpu = false): only primary_only may exist, and
  // the ratio table must be header-only rather than carrying invented numbers.
  const std::string ratios = umbtest::read_text(root / "contention-ratios.csv");
  CHECK(ratios.find("primary_stream") != std::string::npos);
  CHECK(ratios.find("clock_expected_slowdown") != std::string::npos);
  CHECK(umbtest::count_lines(ratios) == 1);
  CHECK(!fs::exists(root / "kv-smoke-concurrent-set0"));

  const fs::path primary = root / "kv-smoke-primary_only-set0";
  CHECK(fs::exists(primary / "metadata.json"));
  const std::string meta = umbtest::read_text(primary / "metadata.json");
  CHECK(meta.find("\"version\": \"1.6\"") != std::string::npos);
  CHECK(meta.find("\"primary_stream\": \"cpu-kv:scan\"") != std::string::npos);
  CHECK(meta.find("\"reference_result\": \"match\"") != std::string::npos);
  CHECK(meta.find("\"mode\": \"primary_only\"") != std::string::npos);

  // Every KV pass verified itself against the single-threaded reference.
  const std::vector<umbtest::RawRow> rows = umbtest::read_raw(primary / "raw.csv");
  bool verified = false;
  for (const auto& row : rows) {
    if (row.phase == "finalize" && row.metric == "verify_ok" && row.value == 1.0) verified = true;
  }
  CHECK(verified);

  fs::remove_all(root);
}
