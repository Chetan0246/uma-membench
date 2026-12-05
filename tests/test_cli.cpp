#include <string>
#include <vector>

#include "test_framework.h"
#include "umembench/cli.h"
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
