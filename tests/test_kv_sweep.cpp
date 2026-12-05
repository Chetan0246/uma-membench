// KV size / selectivity sweep tests (M4.4).
//
// The sweep must emit one row per executed combination with the documented columns, use
// k = max(1, round(selectivity * blocks), skip (not shrink) combinations over budget, and
// handle non-selective operations without pretending selectivity applies.

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "test_framework.h"
#include "test_helpers.h"
#include "umembench/error.h"
#include "umembench/kv.h"

using namespace umb;
using namespace umb::kv;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
  return fs::temp_directory_path() /
         ("umb-kvsweep-" + name + "-" + std::to_string(static_cast<long>(::getpid())));
}

Spec tiny_gather() {
  Spec spec;
  spec.op = Op::GatherBlocks;
  spec.geometry.tokens = 256;
  spec.geometry.layers = 2;
  spec.geometry.kv_heads = 2;
  spec.geometry.head_dim = 32;
  spec.geometry.block_tokens = 16;
  spec.geometry.dtype = DType::Fp16;
  spec.threads = 2;
  spec.warmup = 1;
  spec.repetitions = 2;
  spec.max_size_bytes = 512ull << 20;
  return spec;
}

std::vector<std::string> csv_lines(const fs::path& path) {
  const std::string text = umbtest::read_text(path);
  std::vector<std::string> lines;
  std::string line;
  for (char c : text) {
    if (c == '\n') {
      if (!line.empty()) lines.push_back(line);
      line.clear();
    } else {
      line.push_back(c);
    }
  }
  if (!line.empty()) lines.push_back(line);
  return lines;
}

}  // namespace

TEST(kv_sweep_writes_one_row_per_combination_with_documented_columns) {
  const fs::path root = scratch("rows");
  fs::remove_all(root);

  KvSweepPlan plan;
  plan.base = tiny_gather();
  plan.tokens = {256, 1024};
  plan.selectivities = {0.05, 0.25};
  plan.out_dir = root.string();
  plan.force = true;
  CHECK(run_kv_sweep(plan) == 0);

  const fs::path csv = root / "kv-sweep-summary.csv";
  CHECK(fs::exists(csv));
  const std::vector<std::string> lines = csv_lines(csv);
  CHECK(lines.size() == 1 + 4);  // header + 2 tokens x 2 selectivities

  const std::string header = lines.front();
  for (const char* column :
       {"op", "backend", "tokens", "pool_bytes", "selectivity", "k_blocks", "threads", "pin",
        "fp16_conv", "median_ms", "iqr_ms", "cv", "useful_gbps", "total_gbps"}) {
    CHECK(header.find(column) != std::string::npos);
  }

  // k = max(1, round(selectivity * blocks)); blocks = layers * ceil(tokens/block_tokens).
  auto k_from_line = [](const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    for (char c : line) {
      if (c == ',') {
        fields.push_back(field);
        field.clear();
      } else {
        field.push_back(c);
      }
    }
    fields.push_back(field);
    return fields;
  };
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const std::vector<std::string> fields = k_from_line(lines[i]);
    CHECK(fields.size() >= 14);
    const std::uint64_t tokens = std::stoull(fields[2]);
    const double selectivity = std::stod(fields[4]);
    const auto k = static_cast<std::uint64_t>(std::stoull(fields[5]));
    const std::uint64_t blocks = 2 * ((tokens + 15) / 16);
    const auto expected = static_cast<std::uint64_t>(
        std::llround(selectivity * static_cast<double>(blocks)));
    CHECK(k == std::max<std::uint64_t>(1, expected));
  }
  fs::remove_all(root);
}

TEST(kv_sweep_skips_over_budget_combinations_instead_of_shrinking_them) {
  const fs::path root = scratch("skip");
  fs::remove_all(root);

  KvSweepPlan plan;
  plan.base = tiny_gather();
  plan.base.max_size_bytes = 256ull << 10;  // fits 256 tokens, not 65536
  plan.tokens = {256, 65536};
  plan.selectivities = {0.05};
  plan.out_dir = root.string();
  plan.force = true;
  CHECK(run_kv_sweep(plan) == 0);

  const std::vector<std::string> lines = csv_lines(root / "kv-sweep-summary.csv");
  CHECK(lines.size() == 1 + 1);  // only the small one ran
  // Check the `tokens` column (index 2), not the whole line: pool_bytes for the 256-token
  // run is itself 65536, so a substring search would be meaningless.
  auto token_field = [](const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    for (char c : line) {
      if (c == ',') {
        fields.push_back(field);
        field.clear();
      } else {
        field.push_back(c);
      }
    }
    fields.push_back(field);
    return fields.size() > 2 ? fields[2] : std::string();
  };
  CHECK(token_field(lines[1]) == "256");
  fs::remove_all(root);
}

TEST(kv_sweep_runs_once_per_token_count_for_non_selective_ops) {
  const fs::path root = scratch("nonsel");
  fs::remove_all(root);

  KvSweepPlan plan;
  plan.base = tiny_gather();
  plan.base.op = Op::FullBlockScan;  // does not use a selection
  plan.tokens = {256, 512};
  plan.selectivities = {0.05, 0.25, 0.5};
  plan.out_dir = root.string();
  plan.force = true;
  CHECK(run_kv_sweep(plan) == 0);

  const std::vector<std::string> lines = csv_lines(root / "kv-sweep-summary.csv");
  CHECK(lines.size() == 1 + 2);  // one per token count, selectivity ignored
  fs::remove_all(root);
}

TEST(kv_sweep_with_nothing_runnable_reports_failure) {
  const fs::path root = scratch("empty");
  fs::remove_all(root);
  KvSweepPlan plan;
  plan.base = tiny_gather();
  plan.base.max_size_bytes = 4096;  // every combination exceeds this
  plan.tokens = {256};
  plan.selectivities = {0.05};
  plan.out_dir = root.string();
  plan.force = true;
  CHECK(run_kv_sweep(plan) == 1);
  fs::remove_all(root);
}
