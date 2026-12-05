#include <string>
#include <vector>

#include "test_framework.h"
#include "umembench/cli.h"
#include "umembench/kv.h"
#include "umembench/config.h"
#include "umembench/error.h"

using namespace umb;

namespace {

CliOptions parse(std::vector<std::string> args) { return parse_cli(args); }

}  // namespace

TEST(the_documented_cli_form_maps_to_a_config) {
  // ./uma-bench cpu --workload sequential-read --size-mb 256 --threads 1 --repetitions 10
  const CliOptions options = parse(
      {"cpu", "--workload", "sequential-read", "--size-mb", "256", "--threads", "1",
       "--repetitions", "10"});
  CHECK(options.config.workload == Workload::SequentialRead);
  CHECK(options.config.working_set_bytes == 256ull * 1024 * 1024);
  CHECK(options.config.threads == 1);
  CHECK(options.config.repetitions == 10);
  CHECK(options.config.backend == Backend::Cpu);
  CHECK(options.config.stride_bytes == kAccessWidthBytes);  // sequential => element stride
  CHECK(options.config.pattern == Pattern::Sequential);
  CHECK(!options.sweep);
}

TEST(strided_workloads_take_a_configurable_stride) {
  const CliOptions options =
      parse({"cpu", "--workload", "strided-read", "--size", "4MiB", "--stride", "256B",
             "--repetitions", "10"});
  CHECK(options.config.workload == Workload::StridedRead);
  CHECK(options.config.stride_bytes == 256);
  CHECK(options.config.pattern == Pattern::Stride);

  const CliOptions bytes_form = parse({"cpu", "--workload", "strided-write", "--size", "1MiB",
                                       "--stride-bytes", "128"});
  CHECK(bytes_form.config.stride_bytes == 128);
}

TEST(sequential_workloads_reject_a_stride_override) {
  bool rejected = false;
  try {
    parse({"cpu", "--workload", "sequential-read", "--stride", "64B"});
  } catch (const Error& e) {
    rejected = e.code() == ErrorCode::Config &&
               std::string(e.what()).find("strided-read") != std::string::npos;
  }
  CHECK(rejected);
}

TEST(sweep_flags_are_parsed_without_running) {
  const CliOptions explicit_list =
      parse({"cpu", "--workload", "strided-read", "--sweep", "32KiB,1MiB, 64MiB"});
  CHECK(explicit_list.sweep);
  CHECK(explicit_list.sweep_sizes.size() == 3);
  CHECK(explicit_list.sweep_sizes[0] == 32 * 1024);
  CHECK(explicit_list.sweep_sizes[2] == 64ull * 1024 * 1024);
  CHECK(!explicit_list.sweep_skip_over_budget);  // an explicit list must fit the budget

  const CliOptions preset = parse({"cpu", "--workload", "pointer-chase", "--sweep-preset", "caches"});
  CHECK(preset.sweep);
  CHECK(preset.sweep_preset == "caches");
  CHECK(preset.sweep_skip_over_budget);
}

TEST(gpu_mode_selects_the_vulkan_backend) {
  const CliOptions options = parse({"gpu", "--workload", "strided-read", "--size", "64MiB"});
  CHECK(options.config.backend == Backend::Vulkan);
}

TEST(legacy_flat_form_still_works) {
  const CliOptions options =
      parse({"--set", "workload=random-write", "--set", "working_set=2MiB", "--repetitions", "5",
             "--seed", "999"});
  CHECK(options.config.workload == Workload::RandomWrite);
  CHECK(options.config.working_set_bytes == 2ull * 1024 * 1024);
  CHECK(options.config.seed == 999);
  CHECK(options.config.stride_bytes == 64);  // default stride for strided/random workloads
}

TEST(pin_flag_is_parsed_on_all_three_subcommands) {
  const CliOptions cpu = parse({"cpu", "--workload", "sequential-read", "--size", "1MiB",
                                "--pin", "physical", "--repetitions", "3"});
  CHECK(cpu.config.pin == PinPolicy::Physical);

  const CliOptions kv_options = parse({"kv", "--op", "scan", "--tokens", "256", "--layers", "1",
                                       "--pin", "compact", "--repetitions", "3"});
  CHECK(kv_options.kv_spec.pin == PinPolicy::Compact);

  const CliOptions contention = parse({"contention", "--cpu-workload", "sequential-read",
                                       "--cpu-size", "1MiB", "--pin", "physical",
                                       "--no-gpu", "--repetitions", "3"});
  CHECK(contention.contention.cpu.pin == PinPolicy::Physical);

  // Default preserves the old (unpinned) behaviour.
  CHECK(parse({"cpu", "--workload", "sequential-read", "--size", "1MiB"}).config.pin ==
        PinPolicy::None);

  CHECK_THROWS_CODE(parse({"cpu", "--workload", "sequential-read", "--pin", "sideways"}),
                    ErrorCode::Config);
  CHECK_THROWS_CODE(parse({"kv", "--op", "scan", "--pin", "sideways"}), ErrorCode::Usage);
}

TEST(kv_fp16_conv_and_sweep_flags) {
  const CliOptions scalar = parse({"kv", "--op", "scoring", "--tokens", "256", "--layers", "1",
                                   "--fp16-conv", "scalar", "--repetitions", "3"});
  CHECK(scalar.kv_spec.fp16_conv == kv::Fp16Conv::Scalar);

  const CliOptions f16c = parse({"kv", "--op", "scoring", "--fp16-conv", "f16c"});
  CHECK(f16c.kv_spec.fp16_conv == kv::Fp16Conv::F16c);
  CHECK_THROWS_CODE(parse({"kv", "--op", "scoring", "--fp16-conv", "magic"}), ErrorCode::Usage);

  const CliOptions sweep = parse({"kv", "--op", "gather", "--tokens", "256", "--layers", "1",
                                  "--sweep-tokens", "256,1024",
                                  "--sweep-selectivity", "0.05,0.5"});
  CHECK(sweep.kv_sweep);
  CHECK(sweep.kv_sweep_tokens.size() == 2);
  CHECK(sweep.kv_sweep_tokens[1] == 1024);
  CHECK(sweep.kv_sweep_selectivity.size() == 2);

  // Selectivity and an explicit block count cannot both define the selection.
  bool rejected = false;
  try {
    parse({"kv", "--op", "gather", "--selectivity", "0.2", "--selected-blocks", "4"});
  } catch (const Error& e) {
    rejected = e.code() == ErrorCode::Usage;
  }
  CHECK(rejected);
  CHECK_THROWS_CODE(parse({"kv", "--op", "gather", "--sweep-selectivity", "1.5"}),
                    ErrorCode::Usage);
}

TEST(kv_vulkan_device_flag_is_parsed) {
  const CliOptions explicit_device =
      parse({"kv", "--op", "scan", "--tokens", "256", "--layers", "1",
             "--backend", "vulkan", "--vulkan-device", "1", "--repetitions", "3"});
  CHECK(explicit_device.kv_backend == Backend::Vulkan);
  CHECK(explicit_device.kv_spec.vulkan_device_index == 1);

  const CliOptions automatic =
      parse({"kv", "--op", "scan", "--tokens", "256", "--layers", "1",
             "--backend", "vulkan", "--repetitions", "3"});
  CHECK(automatic.kv_spec.vulkan_device_index == -1);  // rank devices

  CHECK_THROWS_CODE(parse({"kv", "--op", "scan", "--vulkan-device", "x"}), ErrorCode::Usage);
}

TEST(cli_errors_are_specific) {
  CHECK_THROWS_CODE(parse({"cpu", "--size-mb", "0"}), ErrorCode::Usage);
  CHECK_THROWS_CODE(parse({"cpu", "--size-mb", "big"}), ErrorCode::Usage);
  CHECK_THROWS_CODE(parse({"cpu", "--threads"}), ErrorCode::Usage);  // missing value
  CHECK_THROWS_CODE(parse({"cpu", "positional"}), ErrorCode::Usage);
  CHECK_THROWS_CODE(parse({"cpu", "--bogus-flag", "1"}), ErrorCode::Config);  // names valid keys
  CHECK_THROWS_CODE(parse({"cpu", "--workload", "quantum"}), ErrorCode::Config);
}

TEST(help_and_version_short_circuit_without_validation) {
  CHECK(parse({"--help"}).want_help);
  CHECK(parse({"-V"}).want_version);
  CHECK(parse({"--list-backends"}).want_list_backends);
  CHECK(parse({"--print-hardware"}).want_print_hardware);
  CHECK(!usage_text().empty());
  CHECK(usage_text().find("sequential-read") != std::string::npos);
  CHECK(usage_text().find("effective") != std::string::npos);
}

TEST(dry_run_description_documents_the_measurement) {
  const Config cfg = parse({"cpu", "--workload", "random-read", "--size", "1MiB"}).config;
  const std::string text = describe_config(cfg);
  CHECK(text.find("random_read") != std::string::npos);
  CHECK(text.find("effective") != std::string::npos);
  CHECK(text.find("required") != std::string::npos);
}
