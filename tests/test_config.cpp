#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "test_framework.h"
#include "umembench/config.h"
#include "umembench/error.h"

using namespace umb;

TEST(size_suffixes_are_binary) {
  CHECK(parse_size("4096", "t") == 4096);
  CHECK(parse_size("4K", "t") == 4096);
  CHECK(parse_size("4KiB", "t") == 4096);
  CHECK(parse_size("32k", "t") == 32768);
  CHECK(parse_size("64M", "t") == 64ull * 1024 * 1024);
  CHECK(parse_size("64MiB", "t") == 64ull * 1024 * 1024);
  CHECK(parse_size("1.5G", "t") == static_cast<std::uint64_t>(1.5 * 1024 * 1024 * 1024));
  CHECK_THROWS_CODE(parse_size("64 parsecs", "t"), ErrorCode::Config);
  CHECK_THROWS_CODE(parse_size("", "t"), ErrorCode::Config);
}

TEST(unknown_key_is_rejected_with_the_valid_list) {
  Config cfg;
  // Dashes are accepted since M5.2 (`--gpu-memory` == `gpu_memory`), so an unknown key is
  // what must be rejected.
  CHECK_THROWS_CODE(apply_kv(cfg, "not-a-key", "1MiB"), ErrorCode::Config);
  Config dashed;
  apply_kv(dashed, "working-set", "1MiB");
  CHECK(dashed.working_set_bytes == (1ull << 20));  // dashes normalise to underscores
  bool listed = false;
  try {
    apply_kv(cfg, "nonsense", "1");
  } catch (const Error& e) {
    listed = std::string(e.what()).find("valid keys") != std::string::npos;
  }
  CHECK(listed);
}

TEST(unknown_workload_lists_the_valid_names) {
  Config cfg;
  bool listed = false;
  try {
    apply_kv(cfg, "workload", "quantum-read");
  } catch (const Error& e) {
    const std::string what = e.what();
    listed = what.find("sequential-read") != std::string::npos &&
             what.find("random-write") != std::string::npos &&
             what.find("pointer-chase") != std::string::npos;
  }
  CHECK(listed);
}

TEST(kv_aliases_resolve) {
  Config cfg;
  apply_kv(cfg, "workload", "copy");
  CHECK(cfg.workload == Workload::StreamCopy);
  apply_kv(cfg, "workload", "pointer-chase");  // dashes are accepted
  CHECK(cfg.workload == Workload::PointerChase);
  apply_kv(cfg, "workload", "latency_chase");  // M0 alias
  CHECK(cfg.workload == Workload::PointerChase);
  apply_kv(cfg, "workload", "stream_read");  // M0 alias for strided read
  CHECK(cfg.workload == Workload::StridedRead);
  apply_kv(cfg, "backend", "gpu");
  CHECK(cfg.backend == Backend::Vulkan);
  apply_kv(cfg, "force", "yes");
  CHECK(cfg.force);
  apply_kv(cfg, "Working_Set", "8MiB");  // keys are case-insensitive
  CHECK(cfg.working_set_bytes == 8ull * 1024 * 1024);
}

TEST(sequential_workloads_pin_the_element_stride) {
  Config cfg;
  cfg.workload = Workload::SequentialRead;
  cfg.working_set_bytes = 1u << 20;
  validate(cfg);
  CHECK(cfg.stride_bytes == kAccessWidthBytes);
  CHECK(cfg.pattern == Pattern::Sequential);

  // An explicit non-element stride is a mistake, not something to silently ignore.
  Config explicit_stride;
  explicit_stride.workload = Workload::SequentialWrite;
  explicit_stride.working_set_bytes = 1u << 20;
  explicit_stride.explicit_keys.push_back("stride");
  explicit_stride.stride_bytes = 64;
  CHECK_THROWS_CODE(validate(explicit_stride), ErrorCode::Config);

  Config rmw;
  rmw.workload = Workload::SequentialRmw;
  rmw.working_set_bytes = 1u << 20;
  validate(rmw);
  CHECK(rmw.stride_bytes == kAccessWidthBytes);
}

TEST(strided_workloads_require_stride_alignment) {
  Config cfg;
  cfg.workload = Workload::StridedRead;
  cfg.working_set_bytes = 4096;
  cfg.stride_bytes = 24;  // not a multiple of 8
  CHECK_THROWS_CODE(validate(cfg), ErrorCode::Config);

  Config misaligned;
  misaligned.workload = Workload::StridedWrite;
  misaligned.working_set_bytes = 1u << 20;
  misaligned.stride_bytes = 96;  // multiple of 8 but does not divide 1 MiB
  CHECK_THROWS_CODE(validate(misaligned), ErrorCode::Config);
}

TEST(pattern_is_derived_from_the_workload) {
  Config pointer_chase;
  pointer_chase.workload = Workload::PointerChase;
  pointer_chase.pattern = Pattern::Sequential;
  validate(pointer_chase);
  CHECK(pointer_chase.pattern == Pattern::Random);

  Config conflicting;
  conflicting.workload = Workload::SequentialRead;
  conflicting.pattern = Pattern::Random;
  conflicting.explicit_keys.push_back("pattern");
  validate(conflicting);
  CHECK(conflicting.pattern == Pattern::Sequential);
  CHECK(!conflicting.warnings.empty());
}

TEST(validate_rejects_unusable_protocol_values) {
  Config few_reps;
  few_reps.repetitions = 1;
  CHECK_THROWS_CODE(validate(few_reps), ErrorCode::Config);

  Config small;
  small.working_set_bytes = 1024;
  CHECK_THROWS_CODE(validate(small), ErrorCode::Config);

  Config defaults;
  validate(defaults);
  CHECK(defaults.repetitions >= 10);  // documented methodology floor
  CHECK(defaults.warmup >= 1);
}

TEST(memory_budget_is_enforced_with_actionable_text) {
  Config cfg;
  cfg.working_set_bytes = 4ull << 30;  // above the default 2 GiB budget
  bool mentions_budget = false;
  try {
    validate(cfg);
  } catch (const Error& e) {
    const std::string what = e.what();
    mentions_budget = what.find("memory budget") != std::string::npos &&
                      what.find("--max-size") != std::string::npos;
  }
  CHECK(mentions_budget);

  cfg.max_size_bytes = 8ull << 30;
  validate(cfg);  // now accepted deliberately
  CHECK(cfg.max_size_bytes == (8ull << 30));

  // Default budget must not be able to exhaust a 16 GB machine.
  CHECK(kDefaultMaxSizeBytes <= (4ull << 30));
}

TEST(required_memory_accounts_for_copy_and_random_index) {
  Config read_cfg;
  read_cfg.workload = Workload::StridedRead;
  read_cfg.working_set_bytes = 64ull << 20;
  read_cfg.stride_bytes = 64;

  Config copy_cfg = read_cfg;
  copy_cfg.workload = Workload::StreamCopy;

  Config random_cfg = read_cfg;
  random_cfg.workload = Workload::RandomRead;

  CHECK(required_memory_bytes(copy_cfg) > required_memory_bytes(read_cfg));
  CHECK(required_memory_bytes(random_cfg) > required_memory_bytes(read_cfg));
  // random index = 4 bytes per 64-byte element => ~6% overhead on the data
  CHECK(required_memory_bytes(random_cfg) - required_memory_bytes(read_cfg) >= (4ull << 20));
}

TEST(effective_threads_zero_means_all_cpus) {
  Config cfg;
  CHECK(cfg.effective_threads(16) == 16);
  cfg.threads = 3;
  CHECK(cfg.effective_threads(16) == 3);
}

TEST(config_file_parsing_reports_line_numbers) {
  const std::string path = "umb_test_bad_config.conf";
  {
    std::FILE* f = std::fopen(path.c_str(), "w");
    CHECK(f != nullptr);
    if (f == nullptr) return;
    std::fputs("# comment\nworkload = strided-read\nthis line has no equals\n", f);
    std::fclose(f);
  }
  Config cfg;
  bool mentions_line = false;
  try {
    load_config_file(cfg, path);
  } catch (const Error& e) {
    mentions_line = std::string(e.what()).find(":3:") != std::string::npos;
  }
  std::remove(path.c_str());
  CHECK(mentions_line);
  CHECK(cfg.workload == Workload::StridedRead);
}

TEST(human_bytes_round_trips_common_sizes) {
  CHECK(human_bytes(64ull << 20) == "64.00 MiB");
  CHECK(human_bytes(512) == "512 B");
}
