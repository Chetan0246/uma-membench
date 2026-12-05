// KV size / selectivity sweeps (M4.4).
//
// One experiment per (tokens, selectivity) combination, each a normal experiment
// directory with its own metadata and validation verdict. Combinations that would exceed
// the memory budget are skipped with a message — never silently clamped, and never run at
// a different size than requested.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "umembench/error.h"
#include "umembench/kv.h"
#include "umembench/stats.h"

namespace fs = std::filesystem;

namespace umb::kv {
namespace {

bool is_selective(Op op) {
  // top-k, gather, compaction and quantization all operate on a selected subset.
  return op == Op::TopKSelection || op == Op::GatherBlocks || op == Op::CopyCompact ||
         op == Op::QuantDequant;
}

std::string csv_escape(const std::string& value) {
  if (value.find_first_of(",\"\n") == std::string::npos) return value;
  std::string out = "\"";
  for (char c : value) {
    if (c == '"') out += "\"\"";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}

}  // namespace

int run_kv_sweep(const KvSweepPlan& plan) {
  const bool selective = is_selective(plan.base.op);
  std::vector<std::uint64_t> tokens = plan.tokens;
  if (tokens.empty()) tokens.push_back(plan.base.geometry.tokens);

  std::vector<double> selectivities = plan.selectivities;
  if (selectivities.empty()) {
    selectivities.push_back(plan.base.selectivity > 0.0 ? plan.base.selectivity
                                                        : plan.base.selection_ratio);
  }
  if (!selective) {
    if (!plan.selectivities.empty()) {
      std::fprintf(stderr,
                   "note: selectivity does not apply to '%s' (it processes every block); "
                   "running it once per token count with the default selection\n",
                   std::string(kv::cli_name(plan.base.op)).c_str());
    }
    selectivities.resize(1);
    selectivities[0] = plan.base.selectivity > 0.0 ? plan.base.selectivity
                                                   : plan.base.selection_ratio;
  }

  std::vector<KvRunSummary> rows;
  std::vector<std::string> skipped;

  for (const std::uint64_t token_count : tokens) {
    for (const double selectivity : selectivities) {
      Spec spec = plan.base;
      spec.geometry.tokens = token_count;
      spec.selectivity = selectivity;
      // Let the resolved selection drive the run, and keep the denominator consistent.
      const std::uint64_t blocks = spec.geometry.blocks();
      spec.selected_blocks = 0;
      const auto k = static_cast<std::uint64_t>(
          std::llround(selectivity * static_cast<double>(blocks)));
      spec.selection_ratio = static_cast<double>(std::max<std::uint64_t>(1, k)) /
                             static_cast<double>(std::max<std::uint64_t>(1, blocks));

      try {
        validate(spec, "kv sweep");
      } catch (const Error& e) {
        if (e.code() == ErrorCode::Config) {
          skipped.push_back(std::to_string(token_count) + " tokens / selectivity " +
                            std::to_string(selectivity) + ": " + e.what());
          std::fprintf(stderr, "skipping %llu tokens (selectivity %.3f): %s\n",
                       static_cast<unsigned long long>(token_count), selectivity, e.what());
          continue;
        }
        throw;
      }

      KvRunSummary summary;
      run_kv_experiment(spec, plan.out_dir, plan.force, &summary);
      rows.push_back(summary);
    }
  }

  if (rows.empty()) {
    std::fprintf(stderr, "kv sweep produced no runs (all combinations were skipped)\n");
    return 1;
  }

  const fs::path path = fs::path(plan.out_dir) / "kv-sweep-summary.csv";
  std::ofstream out(path);
  if (!out) throw Error(ErrorCode::Runtime, "cannot write " + path.string());
  out << "op,backend,tokens,pool_bytes,selectivity,k_blocks,threads,pin,fp16_conv,median_ms,"
         "iqr_ms,cv,useful_gbps,total_gbps\n";
  for (const auto& row : rows) {
    out << row.op << ',' << row.backend << ',' << row.tokens << ',' << row.pool_bytes << ','
        << row.selectivity << ',' << row.k_blocks << ',' << row.threads << ','
        << csv_escape(row.pin) << ',' << csv_escape(row.fp16_conv) << ',' << row.median_ms << ','
        << row.iqr_ms << ',' << row.cv << ',' << row.useful_gbps << ',' << row.total_gbps << '\n';
  }
  out.close();

  std::printf("\n%-22s %8s %12s %10s %10s %10s %10s\n", "op", "tokens", "selectivity",
              "k_blocks", "GB/s", "total GB/s", "median ms");
  for (const auto& row : rows) {
    std::printf("%-22s %8llu %12.4f %10llu %10.3f %10.3f %10.3f\n", row.op.c_str(),
                static_cast<unsigned long long>(row.tokens), row.selectivity,
                static_cast<unsigned long long>(row.k_blocks), row.useful_gbps, row.total_gbps,
                row.median_ms);
  }
  std::printf("\n%d run(s) written to %s\n", static_cast<int>(rows.size()), path.string().c_str());
  if (!skipped.empty()) {
    std::printf("%zu combination(s) skipped (memory budget); see stderr and the report\n",
                skipped.size());
  }
  return 0;
}

}  // namespace umb::kv
