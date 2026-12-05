// End-to-end KV experiments: artefacts, phases, validation status, profile I/O.
// Performance assertions are structural (bytes > 0, monotone with size), never
// absolute numbers.

#include <unistd.h>

#include <filesystem>
#include <set>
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
         ("umb-kv-" + name + "-" + std::to_string(static_cast<long>(::getpid())));
}

Spec tiny(Op op) {
  Spec spec;
  spec.op = op;
  spec.geometry.tokens = 128;
  spec.geometry.layers = 2;
  spec.geometry.kv_heads = 2;
  spec.geometry.head_dim = 32;
  spec.geometry.block_tokens = 16;
  spec.geometry.dtype = DType::Fp16;
  spec.selection_ratio = 0.25;
  spec.threads = 2;
  spec.warmup = 1;
  spec.repetitions = 3;
  spec.seed = 99;
  spec.label = "tiny";
  return spec;
}

}  // namespace

TEST(kv_experiment_produces_complete_artefacts_for_every_op) {
  const fs::path root = scratch("ops");
  fs::remove_all(root);

  for (const Op op : {Op::FullBlockScan, Op::BlockScoring, Op::TopKSelection, Op::GatherBlocks,
                      Op::CopyCompact, Op::QuantDequant, Op::MetadataTraversal}) {
    CHECK(run_kv_experiment(tiny(op), root.string(), true) == 0);
  }

  for (const auto& entry : fs::directory_iterator(root)) {
    if (!entry.is_directory()) continue;
    const fs::path dir = entry.path();
    CHECK(fs::exists(dir / "metadata.json"));
    CHECK(fs::exists(dir / "raw.csv"));

    const std::string meta = umbtest::read_text(dir / "metadata.json");
    CHECK(meta.find("\"kv\"") != std::string::npos);
    CHECK(meta.find("\"traffic\"") != std::string::npos);
    CHECK(meta.find("\"useful_bytes\"") != std::string::npos);
    CHECK(meta.find("\"total_traffic_bytes\"") != std::string::npos);
    CHECK(meta.find("\"result\": \"match\"") != std::string::npos);

    bool prepare = false, finalize = false, verified = false, measured = false;
    for (const auto& row : umbtest::read_raw(dir / "raw.csv")) {
      if (row.phase == "prepare" && row.metric == "reference_ms") prepare = true;
      if (row.phase == "prepare" && row.metric == "alloc_ms") prepare = true;
      if (row.phase == "finalize" && row.metric == "verify_ok" && row.value == 1.0) verified = true;
      if (row.phase == "finalize") finalize = true;
      if (row.phase == "measured" && row.metric == "effective_bandwidth_gbps") measured = true;
    }
    CHECK(prepare);    // allocation/init/reference time is reported separately
    CHECK(finalize);
    CHECK(verified);   // every run validated itself against the reference
    CHECK(measured);
  }
  fs::remove_all(root);
}

TEST(kv_traffic_scales_with_the_working_set) {
  const fs::path root = scratch("scale");
  fs::remove_all(root);

  auto useful_bytes_for = [&root](std::uint64_t tokens) {
    Spec spec = tiny(Op::FullBlockScan);
    spec.geometry.tokens = tokens;
    spec.warmup = 0;
    spec.repetitions = 2;
    spec.label = "scale";
    CHECK(run_kv_experiment(spec, root.string(), true) == 0);
    const fs::path dir = umbtest::only_experiment_dir(root);
    for (const auto& row : umbtest::read_raw(dir / "raw.csv")) {
      if (row.phase == "measured" && row.metric == "useful_bytes") return row.value;
    }
    return 0.0;
  };

  const double small = useful_bytes_for(64);
  const double large = useful_bytes_for(256);
  CHECK(small > 0.0);
  CHECK(large > small);  // structural: more tokens => more useful bytes
  fs::remove_all(root);
}

TEST(kv_experiment_refuses_to_overwrite_without_force) {
  const fs::path root = scratch("force");
  fs::remove_all(root);
  Spec spec = tiny(Op::GatherBlocks);
  CHECK(run_kv_experiment(spec, root.string(), false) == 0);
  CHECK_THROWS_CODE(run_kv_experiment(spec, root.string(), false), ErrorCode::Config);
  CHECK(run_kv_experiment(spec, root.string(), true) == 0);
  fs::remove_all(root);
}

TEST(kv_disabled_validation_is_recorded_as_such) {
  const fs::path root = scratch("novalidate");
  fs::remove_all(root);
  Spec spec = tiny(Op::FullBlockScan);
  spec.validate = false;
  CHECK(run_kv_experiment(spec, root.string(), true) == 0);
  const fs::path dir = umbtest::only_experiment_dir(root);
  const std::string meta = umbtest::read_text(dir / "metadata.json");
  CHECK(meta.find("\"result\": \"disabled\"") != std::string::npos);
  CHECK(meta.find("\"enabled\": false") != std::string::npos);
  fs::remove_all(root);
}

TEST(kv_profile_json_round_trips_through_the_loader) {
  const fs::path root = scratch("profile");
  fs::remove_all(root);
  fs::create_directories(root);

  Spec spec = tiny(Op::GatherBlocks);
  spec.geometry.dtype = DType::Fp32;
  spec.selected_blocks = 3;
  spec.access = Access::Random;
  const fs::path profile = root / "profile.json";
  {
    std::ofstream out(profile);
    out << spec_to_json(spec);
  }
  const Spec loaded = load_profile_json(profile.string());
  CHECK(loaded.op == spec.op);
  CHECK(loaded.geometry.tokens == spec.geometry.tokens);
  CHECK(loaded.geometry.layers == spec.geometry.layers);
  CHECK(loaded.geometry.head_dim == spec.geometry.head_dim);
  CHECK(loaded.geometry.dtype == DType::Fp32);
  CHECK(loaded.selected_blocks == 3);
  CHECK(loaded.access == Access::Random);
  CHECK(loaded.repetitions == spec.repetitions);
  CHECK(loaded.selected() == 3);

  fs::remove_all(root);
}

TEST(kv_profile_rejects_unsupported_dtypes_explicitly) {
  const fs::path root = scratch("badprofile");
  fs::remove_all(root);
  fs::create_directories(root);
  const fs::path profile = root / "bad.json";
  {
    std::ofstream out(profile);
    out << R"({"geometry": {"tokens": 128, "layers": 1, "kv_heads": 2, "head_dim": 16,
             "dtype": "bf16", "block_tokens": 16}})";
  }
  bool mentioned = false;
  try {
    load_profile_json(profile.string());
  } catch (const Error& e) {
    const std::string what = e.what();
    mentioned = what.find("bf16") != std::string::npos &&
                what.find("fp32") != std::string::npos;  // lists what IS supported
  }
  CHECK(mentioned);
  fs::remove_all(root);
}
