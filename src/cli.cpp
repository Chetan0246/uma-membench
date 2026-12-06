#include "umembench/cli.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "umembench/error.h"
#include "umembench/contention.h"
#include "umembench/kv.h"
#include "umembench/runner.h"
#include "umembench/version.h"

namespace umb {
namespace {

/// `--size-mb 256` means 256 MiB. Kept separate from --size/--working-set (which take
/// explicit binary suffixes) because "MB" is ambiguous in the wild and a benchmark
/// must not guess.
std::uint64_t size_mb_to_bytes(const std::string& text, const std::string& flag) {
  std::size_t pos = 0;
  double mb = 0.0;
  try {
    mb = std::stod(text, &pos);
  } catch (const std::exception&) {
    throw Error(ErrorCode::Usage, flag + " expects a number of MiB, got '" + text + "'");
  }
  if (pos != text.size() || !std::isfinite(mb) || mb <= 0.0) {
    throw Error(ErrorCode::Usage, flag + " expects a positive number of MiB, got '" + text + "'");
  }
  return static_cast<std::uint64_t>(mb * 1024.0 * 1024.0);
}

std::vector<std::uint64_t> parse_size_list(const std::string& text) {
  std::vector<std::uint64_t> sizes;
  std::string token;
  for (std::size_t i = 0; i <= text.size(); ++i) {
    const char c = (i < text.size()) ? text[i] : ',';
    if (c == ',' || c == ' ' || c == ';') {
      if (!token.empty()) {
        sizes.push_back(parse_size(token, "--sweep"));
        token.clear();
      }
      continue;
    }
    token.push_back(c);
  }
  if (sizes.empty()) throw Error(ErrorCode::Usage, "--sweep needs a comma-separated size list");
  return sizes;
}

bool is_subcommand(const std::string& s) { return s == "cpu" || s == "gpu" || s == "run"; }

/// Comma/space separated list of fractions, each in (0, 1].
std::vector<double> parse_float_list(const std::string& text, const std::string& flag) {
  std::vector<double> values;
  std::string token;
  for (std::size_t i = 0; i <= text.size(); ++i) {
    const char c = (i < text.size()) ? text[i] : ',';
    if (c == ',' || c == ' ' || c == ';') {
      if (!token.empty()) {
        std::size_t used = 0;
        double v = 0.0;
        try {
          v = std::stod(token, &used);
        } catch (const std::exception&) {
          throw Error(ErrorCode::Usage, flag + " expects numbers, got '" + token + "'");
        }
        if (used != token.size() || !(v > 0.0) || v > 1.0) {
          throw Error(ErrorCode::Usage,
                      flag + " values must be fractions in (0, 1], got '" + token + "'");
        }
        values.push_back(v);
        token.clear();
      }
      continue;
    }
    token.push_back(c);
  }
  if (values.empty()) throw Error(ErrorCode::Usage, flag + " needs at least one value");
  return values;
}

}  // namespace

std::string usage_text() {
  return R"(uma-bench - reproducible CPU / integrated-GPU memory characterization

Usage:
  uma-bench cpu --workload <name> [options]      run one CPU memory experiment
  uma-bench gpu --workload <name> [options]      run one GPU experiment (read kernels only)
  uma-bench contention [options]                 CPU-only / GPU-only / concurrent conditions
  uma-bench kv [options]                         KV-shaped workloads (scan/scoring/topk/gather/
                                                 compact/quant/metadata)
  uma-bench run [--set key=value ...]            legacy flat form (M0 compatible)
  uma-bench --list-backends | --print-hardware | --version | --help

Workloads (CPU):
  sequential-read    contiguous 64-bit loads, element stride (8 B)
  sequential-write   contiguous 64-bit stores
  sequential-rmw     contiguous load+add+store (read-modify-write)
  strided-read       loads spaced by --stride (default 64 B = one cache line)
  strided-write      stores spaced by --stride
  random-read        every slot read exactly once in seeded pseudo-random order
  random-write       every slot written exactly once in seeded pseudo-random order
  pointer-chase      dependent-load latency chain (reports ns/access, not GB/s)
  stream-copy        src read + dst write (extra baseline workload)

Options:
  --workload <name>          workload (dashes or underscores both accepted)
  --size <size>              working set, binary suffixes: 32KiB, 256MiB, 1GiB
  --size-mb <number>         working set in MiB (shorthand for --size <n>MiB)
  --threads <n>              worker threads (0 = all allowed CPUs)
  --stride <size>            stride for strided-*/random-*/pointer-chase (default 64B)
  --stride-bytes <n>         same, in bytes
  --repetitions <n>          measured repetitions (default 10, minimum 2)
  --warmup <n>               discarded warm-up repetitions (default 3)
  --seed <n>                 seed for content, permutations and chains (default 12345)
  --accumulators <1|4>       independent read accumulators (default 4; 1 = serial chain)
  --max-size <size>          memory budget per run (default 2GiB)
  --out <dir>                result root (default results)
  --name <text>              free-form experiment label
  --experiment-id <id>       fixed id instead of a generated one
  --sweep <list>             run one experiment per size, e.g. 32KiB,1MiB,64MiB
  --sweep-preset <name>      derived size list; available: caches
  --force                    replace an existing experiment directory
  --dry-run                  print the resolved configuration and exit
  -c, --config <file>        load a key = value config file (CLI flags win)
  -s, --set <key=value>      set any config key explicitly (repeatable)

Contention mode (cpu + integrated GPU running at the same time):
  --cpu-workload <name>   --cpu-size <size>   --cpu-stride <size>   --cpu-seed <n>
  --gpu-workload <name>   --gpu-size <size>   --gpu-stride <size>   --gpu-seed <n>
  --threads <n>           CPU worker threads (0 = all allowed CPUs)
  --warmup <n>            --repetitions <n>   same protocol on both streams
  --sets <n>              repeat the whole condition set (run-to-run variability)
  --cooldown-ms <n>       rest between conditions (recorded; not a thermal proxy)
  --order-seed <n>        seed for the randomised execution order
  --pin <none|physical|compact>  worker affinity for the CPU stream (default none)
  --no-randomize-order    run conditions in a fixed order
  --no-gpu                CPU-only baseline only (recorded as such)
  --scenario <label>      label used in experiment ids and reports
  -c, --config <file>     contention config (cpu_*/gpu_* keys)

  Conditions: cpu_only, gpu_only (if a GPU backend is verified), concurrent.
  Outputs: one experiment directory per condition + contention.json,
  contention-summary.csv, contention-ratios.csv in --out.

KV contention mode (M6: a KV operation as the primary stream against a memory aggressor):
  --kv-op <name>          scan | scoring | topk | gather | compact | quant | metadata
  --kv-backend <cpu|gpu>  where the KV operation runs (default cpu)
  --kv-profile <file>     KV geometry profile (flags win over the file)
  --kv-tokens <n>         tokens per layer   --kv-selectivity <0..1>
  --kv-dtype <fp32|fp16>  --kv-access <sequential|strided|random>
  --fp16-conv <auto|f16c|scalar>  --gpu-memory <zero-copy|staged>
  --vulkan-device <index>
  The other stream is the aggressor: a GPU sequential/random read (64 MiB..256 MiB) when
  the KV op runs on the CPU, a pinned 4- or 8-thread CPU sequential/random read when it
  runs on the GPU. Sets: primary_only, aggressor_only, concurrent (--sets >= 3 required).

KV mode (synthetic KV-cache operations; see docs/kv_workload_model.md):
  --op <name>             scan | scoring | topk | gather | compact | quant | metadata
  --profile <file.json>   workload profile (geometry + workload + run sections)
  --tokens <n>            tokens per layer        --layers <n>
  --kv-heads <n>          KV heads per layer     --head-dim <n>
  --dtype <fp32|fp16>     storage format         --block-tokens <n>
  --selected-blocks <k>   explicit selection     --selection-ratio <0..1>
  --access <seq|strided|random>                  --stride-blocks <n>
  --fp16-conv <auto|f16c|scalar>  FP16 decode path (default auto; recorded in metadata)
  --pin <none|physical|compact>  worker affinity (default none; recorded in metadata)
  --backend <cpu|vulkan>         KV execution engine (default cpu)
  --gpu-memory <zero-copy|staged> Vulkan memory path (default zero-copy)
  --vulkan-device <index>        select a Vulkan device explicitly (default: rank them)
  --threads <n> --warmup <n> --repetitions <n> --seed <n> --max-size <size>
  --out <dir> --force --no-validate --dry-run --print-profile

Measurement contract:
  Every repetition reports its own row in raw.csv (phase=measured). Warm-up rows are
  kept with phase=warmup. Allocation, initialization and verification are reported
  as phase=prepare / phase=finalize and never mixed into the statistics.
  Throughput is *effective* bandwidth over the bytes defined for the workload
  (see metadata.workload.bytes_transferred_definition); it is not DRAM bandwidth.

Exit codes:
  0 success   1 usage   2 config   3 backend unavailable   4 runtime   5 verification
)";
}

std::string describe_config(const Config& cfg) {
  std::ostringstream os;
  os << "name          = " << cfg.name << '\n';
  os << "backend       = " << to_string(cfg.backend) << '\n';
  os << "workload      = " << cli_name(cfg.workload) << " (" << to_string(cfg.workload) << ")\n";
  os << "pattern       = " << to_string(cfg.pattern) << " (derived from the workload)\n";
  os << "working_set   = " << cfg.working_set_bytes << " bytes ("
     << human_bytes(cfg.working_set_bytes) << ")\n";
  os << "stride        = " << cfg.stride_bytes << " bytes\n";
  os << "elements      = " << element_count(cfg.working_set_bytes, cfg.stride_bytes) << '\n';
  os << "threads       = " << cfg.threads << " (0 = all allowed CPUs)\n";
  os << "warmup        = " << cfg.warmup << '\n';
  os << "repetitions   = " << cfg.repetitions << '\n';
  os << "seed          = " << cfg.seed << '\n';
  os << "accumulators  = " << cfg.accumulators << " (read kernels)\n";
  os << "max_size      = " << cfg.max_size_bytes << " bytes ("
     << human_bytes(cfg.max_size_bytes) << ")\n";
  os << "required      = " << required_memory_bytes(cfg) << " bytes ("
     << human_bytes(required_memory_bytes(cfg)) << ")\n";
  os << "out           = " << cfg.out_dir << '\n';
  os << "experiment_id = " << (cfg.experiment_id.empty() ? "<generated at run time>"
                                                         : cfg.experiment_id)
     << '\n';
  os << "transfer_def  = " << transfer_definition(cfg.workload) << '\n';
  for (const auto& w : cfg.warnings) os << "warning       : " << w << '\n';
  return os.str();
}

namespace {

/// Parses the `contention` subcommand. Keys map onto the same contention config
/// format the `--config` file uses, so flags and files cannot drift apart.
CliOptions parse_contention_cli(const std::vector<std::string>& args, std::size_t i) {
  CliOptions options;
  options.contention_mode = true;
  std::vector<std::pair<std::string, std::string>> kv;
  std::string config_path;
  bool no_gpu = false;

  // A KV profile must be loaded before the flags are applied, so a flag always wins over
  // the file (same rule as the `kv` subcommand).
  for (std::size_t k = i; k + 1 < args.size(); ++k) {
    if (args[k] == "--kv-profile") {
      kv.emplace_back("kv_profile", args[k + 1]);
      break;
    }
  }

  auto next_value = [&](const std::string& flag) -> std::string {
    if (i + 1 >= args.size()) throw Error(ErrorCode::Usage, flag + " requires a value");
    return args[++i];
  };

  // flag -> contention key(s)
  const std::map<std::string, std::vector<std::string>> simple_keys = {
      {"--cpu-workload", {"cpu_workload"}},
      {"--cpu-size", {"cpu_size"}},
      {"--cpu-stride", {"cpu_stride"}},
      {"--cpu-seed", {"cpu_seed"}},
      {"--cpu-accumulators", {"cpu_accumulators"}},
      {"--gpu-workload", {"gpu_workload"}},
      {"--gpu-size", {"gpu_size"}},
      {"--gpu-stride", {"gpu_stride"}},
      {"--gpu-seed", {"gpu_seed"}},
      {"--seed", {"cpu_seed", "gpu_seed"}},
      {"--threads", {"threads"}},
      {"--warmup", {"warmup"}},
      {"--repetitions", {"repetitions"}},
      {"--sets", {"sets"}},
      {"--cooldown-ms", {"cooldown_ms"}},
      {"--order-seed", {"order_seed"}},
      {"--scenario", {"scenario"}},
      {"--name", {"scenario"}},
      {"--out", {"out"}},
      {"--pin", {"pin"}},
  };

  for (; i < args.size(); ++i) {
    const std::string arg = args[i];
    if (arg == "-h" || arg == "--help") {
      options.want_help = true;
    } else if (arg == "-V" || arg == "--version") {
      options.want_version = true;
    } else if (arg == "--list-backends") {
      options.want_list_backends = true;
    } else if (arg == "--print-hardware") {
      options.want_print_hardware = true;
    } else if (arg == "--dry-run") {
      options.dry_run = true;
    } else if (arg == "--no-gpu") {
      no_gpu = true;
    } else if (arg == "--no-randomize-order") {
      kv.emplace_back("randomize_order", "false");
    } else if (arg == "--force") {
      kv.emplace_back("force", "true");
    } else if (arg == "-c" || arg == "--config") {
      config_path = next_value(arg);
    } else if (arg == "--size-mb" || arg == "--cpu-size-mb") {
      kv.emplace_back("cpu_size", std::to_string(size_mb_to_bytes(next_value(arg), arg)));
    } else if (arg == "--size" || arg == "--working-set") {
      kv.emplace_back("cpu_size", next_value(arg));
    } else if (arg == "--stride") {
      kv.emplace_back("cpu_stride", next_value(arg));
    } else if (arg == "--workload") {
      kv.emplace_back("cpu_workload", next_value(arg));
    } else if (arg == "--kv-op") {
      kv.emplace_back("kv_op", next_value(arg));
    } else if (arg == "--kv-backend") {
      kv.emplace_back("kv_backend", next_value(arg));
    } else if (arg == "--kv-profile") {
      (void)next_value(arg);  // already queued by the pre-scan above
    } else if (arg == "--kv-tokens" || arg == "--kv-size") {
      kv.emplace_back("kv_tokens", next_value(arg));
    } else if (arg == "--kv-selectivity") {
      kv.emplace_back("kv_selectivity", next_value(arg));
    } else if (arg == "--kv-dtype") {
      kv.emplace_back("kv_dtype", next_value(arg));
    } else if (arg == "--kv-access") {
      kv.emplace_back("kv_access", next_value(arg));
    } else if (arg == "--fp16-conv") {
      kv.emplace_back("fp16_conv", next_value(arg));
    } else if (arg == "--gpu-memory") {
      kv.emplace_back("gpu_memory", next_value(arg));
    } else if (arg == "--vulkan-device") {
      kv.emplace_back("vulkan_device", next_value(arg));
    } else if (arg == "--gpu-size-mb") {
      kv.emplace_back("gpu_size", std::to_string(size_mb_to_bytes(next_value(arg), arg)));
    } else if (arg == "--cpu-stride-bytes") {
      kv.emplace_back("cpu_stride", next_value(arg) + "B");
    } else if (arg == "--gpu-stride-bytes") {
      kv.emplace_back("gpu_stride", next_value(arg) + "B");
    } else if (simple_keys.count(arg) != 0) {
      const std::string value = next_value(arg);
      for (const auto& key : simple_keys.at(arg)) kv.emplace_back(key, value);
    } else {
      throw Error(ErrorCode::Usage,
                  "unexpected contention argument '" + arg +
                      "' (see 'uma-bench --help' for the contention flags)");
    }
  }

  if (!config_path.empty()) load_contention_config(options.contention, config_path);
  for (const auto& [key, value] : kv) apply_contention_kv(options.contention, key, value);
  options.contention.include_gpu = !no_gpu;

  if (options.want_help || options.want_version || options.want_list_backends ||
      options.want_print_hardware) {
    return options;
  }
  validate_contention_plan(options.contention);
  return options;
}

}  // namespace

namespace {

/// Parses the `kv` subcommand. Flags map onto the same Spec a JSON profile produces,
/// so a profile and an explicit command line are interchangeable.
CliOptions parse_kv_cli(const std::vector<std::string>& args, std::size_t i) {
  CliOptions options;
  options.kv_mode = true;
  bool print_profile = false;

  // The profile must be loaded *before* the flags are applied, so that a flag always
  // wins over the file. (The first version loaded it afterwards and tried to re-apply
  // "anything that differs from the default", which silently ignored flags whose value
  // happened to equal the default - e.g. --fp16-conv scalar was lost.)
  {
    const std::size_t start = i;
    for (std::size_t k = start; k + 1 < args.size(); ++k) {
      if (args[k] == "--profile" || args[k] == "-c" || args[k] == "--config") {
        options.kv_spec = kv::load_profile_json(args[k + 1]);
        break;
      }
    }
  }

  auto next_value = [&](const std::string& flag) -> std::string {
    if (i + 1 >= args.size()) throw Error(ErrorCode::Usage, flag + " requires a value");
    return args[++i];
  };
  auto to_int = [](const std::string& flag, const std::string& text) {
    try {
      std::size_t pos = 0;
      const long long v = std::stoll(text, &pos);
      if (pos != text.size()) throw std::invalid_argument("trailing");
      return static_cast<int>(v);
    } catch (const std::exception&) {
      throw Error(ErrorCode::Usage, flag + " expects an integer, got '" + text + "'");
    }
  };

  for (; i < args.size(); ++i) {
    const std::string arg = args[i];
    if (arg == "-h" || arg == "--help") {
      options.want_help = true;
    } else if (arg == "-V" || arg == "--version") {
      options.want_version = true;
    } else if (arg == "--list-backends") {
      options.want_list_backends = true;
    } else if (arg == "--print-hardware") {
      options.want_print_hardware = true;
    } else if (arg == "--dry-run") {
      options.dry_run = true;
    } else if (arg == "--print-profile") {
      print_profile = true;
    } else if (arg == "--no-validate") {
      options.kv_spec.validate = false;
    } else if (arg == "--force") {
      options.kv_force = true;
    } else if (arg == "--profile" || arg == "-c" || arg == "--config") {
      (void)next_value(arg);  // already loaded in the pre-scan above
    } else if (arg == "--out") {
      options.kv_out_dir = next_value(arg);
    } else if (arg == "--op") {
      const std::string value = next_value(arg);
      if (!kv::parse_op(value, options.kv_spec.op)) {
        throw Error(ErrorCode::Usage,
                    "--op expects scan|scoring|topk|gather|compact|quant|metadata, got '" + value +
                        "'");
      }
    } else if (arg == "--access") {
      const std::string value = next_value(arg);
      if (!kv::parse_access(value, options.kv_spec.access)) {
        throw Error(ErrorCode::Usage,
                    "--access expects sequential|strided|random, got '" + value + "'");
      }
    } else if (arg == "--dtype") {
      const std::string value = next_value(arg);
      if (!kv::parse_dtype(value, options.kv_spec.geometry.dtype)) {
        throw Error(ErrorCode::Usage, "--dtype expects fp32|fp16, got '" + value + "'");
      }
    } else if (arg == "--vulkan-device") {
      const std::string value = next_value(arg);
      try {
        options.kv_spec.vulkan_device_index = std::stoi(value);
      } catch (const std::exception&) {
        throw Error(ErrorCode::Usage, "--vulkan-device expects an integer, got '" + value + "'");
      }
    } else if (arg == "--gpu-memory") {
      const std::string value = next_value(arg);
      if (!parse_gpu_memory(value, options.kv_spec.gpu_memory)) {
        throw Error(ErrorCode::Usage,
                    "--gpu-memory expects zero-copy|staged, got '" + value + "'");
      }
    } else if (arg == "--backend") {
      const std::string value = next_value(arg);
      if (value == "cpu") {
        options.kv_backend = Backend::Cpu;
      } else if (value == "vulkan" || value == "gpu") {
        options.kv_backend = Backend::Vulkan;
      } else {
        throw Error(ErrorCode::Usage, "--backend expects cpu|vulkan, got '" + value + "'");
      }
    } else if (arg == "--pin") {
      const std::string value = next_value(arg);
      if (!parse_pin_policy(value, options.kv_spec.pin)) {
        throw Error(ErrorCode::Usage,
                    "--pin expects none|physical|compact, got '" + value + "'");
      }
    } else if (arg == "--fp16-conv") {
      const std::string value = next_value(arg);
      if (!kv::parse_fp16_conv(value, options.kv_spec.fp16_conv)) {
        throw Error(ErrorCode::Usage,
                    "--fp16-conv expects auto|f16c|scalar, got '" + value + "'");
      }
    } else if (arg == "--tokens") {
      options.kv_spec.geometry.tokens =
          static_cast<std::uint64_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--layers") {
      options.kv_spec.geometry.layers =
          static_cast<std::uint32_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--kv-heads" || arg == "--heads") {
      options.kv_spec.geometry.kv_heads =
          static_cast<std::uint32_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--head-dim") {
      options.kv_spec.geometry.head_dim =
          static_cast<std::uint32_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--block-tokens") {
      options.kv_spec.geometry.block_tokens =
          static_cast<std::uint32_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--selected-blocks") {
      options.kv_spec.selected_blocks = static_cast<std::uint64_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--selection-ratio") {
      try {
        options.kv_spec.selection_ratio = std::stod(next_value(arg));
      } catch (const std::exception&) {
        throw Error(ErrorCode::Usage, "--selection-ratio expects a number in [0, 1]");
      }
    } else if (arg == "--stride-blocks") {
      options.kv_spec.stride_blocks = static_cast<std::uint32_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--threads") {
      options.kv_spec.threads = to_int(arg, next_value(arg));
    } else if (arg == "--warmup") {
      options.kv_spec.warmup = to_int(arg, next_value(arg));
    } else if (arg == "--repetitions") {
      options.kv_spec.repetitions = to_int(arg, next_value(arg));
    } else if (arg == "--seed") {
      options.kv_spec.seed = static_cast<std::uint64_t>(to_int(arg, next_value(arg)));
    } else if (arg == "--max-size") {
      options.kv_spec.max_size_bytes = parse_size(next_value(arg), "--max-size");
    } else if (arg == "--name") {
      options.kv_spec.label = next_value(arg);
    } else if (arg == "--selectivity") {
      const std::string value = next_value(arg);
      try {
        options.kv_selectivity = std::stod(value);
      } catch (const std::exception&) {
        throw Error(ErrorCode::Usage, "--selectivity expects a fraction in (0, 1]");
      }
      options.kv_selectivity_given = true;
    } else if (arg == "--sweep-tokens") {
      options.kv_sweep_tokens = parse_size_list(next_value(arg));
      options.kv_sweep = true;
    } else if (arg == "--sweep-selectivity") {
      options.kv_sweep_selectivity = parse_float_list(next_value(arg), arg);
      options.kv_sweep = true;
    } else {
      throw Error(ErrorCode::Usage, "unexpected kv argument '" + arg + "' (see 'uma-bench --help')");
    }
  }

  if (options.want_help || options.want_version || options.want_list_backends ||
      options.want_print_hardware) {
    return options;
  }
  if (options.kv_selectivity_given && options.kv_spec.selected_blocks != 0) {
    throw Error(ErrorCode::Usage,
                "--selectivity and --selected-blocks are mutually exclusive; use one of them");
  }
  kv::validate(options.kv_spec, "kv");

  if (print_profile) {
    std::printf("%s", kv::spec_to_json(options.kv_spec).c_str());
    options.want_help = false;
    options.dry_run = false;
    options.kv_mode = false;  // printing is the whole action
  }
  return options;
}

}  // namespace

CliOptions parse_cli(const std::vector<std::string>& args) {
  CliOptions options;
  std::vector<std::pair<std::string, std::string>> overrides;  // applied after the config file
  std::string config_path;
  std::size_t i = 0;

  if (i < args.size() && args[i] == "contention") {
    return parse_contention_cli(args, i + 1);
  }
  if (i < args.size() && args[i] == "kv") {
    return parse_kv_cli(args, i + 1);
  }
  if (i < args.size() && is_subcommand(args[i])) {
    const std::string mode = args[i++];
    if (mode == "gpu") overrides.emplace_back("backend", "vulkan");
    if (mode == "cpu") overrides.emplace_back("backend", "cpu");
  }

  auto next_value = [&](const std::string& flag) -> std::string {
    if (i + 1 >= args.size()) throw Error(ErrorCode::Usage, flag + " requires a value");
    return args[++i];
  };

  for (; i < args.size(); ++i) {
    const std::string arg = args[i];

    if (arg == "-h" || arg == "--help") {
      options.want_help = true;
    } else if (arg == "-V" || arg == "--version") {
      options.want_version = true;
    } else if (arg == "--list-backends") {
      options.want_list_backends = true;
    } else if (arg == "--print-hardware") {
      options.want_print_hardware = true;
    } else if (arg == "--dry-run") {
      options.dry_run = true;
    } else if (arg == "--force") {
      overrides.emplace_back("force", "true");
    } else if (arg == "-c" || arg == "--config") {
      config_path = next_value(arg);
    } else if (arg == "-s" || arg == "--set") {
      const std::string kv = next_value(arg);
      const auto eq = kv.find('=');
      if (eq == std::string::npos) {
        throw Error(ErrorCode::Usage, "--set expects key=value, got '" + kv + "'");
      }
      overrides.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
    } else if (arg == "--size-mb") {
      overrides.emplace_back("working_set", std::to_string(size_mb_to_bytes(next_value(arg), arg)));
    } else if (arg == "--stride-bytes") {
      overrides.emplace_back("stride", next_value(arg) + "B");
    } else if (arg == "--size" || arg == "--working-set") {
      overrides.emplace_back("working_set", next_value(arg));
    } else if (arg == "--workload" || arg == "--pattern" || arg == "--threads" ||
               arg == "--warmup" || arg == "--repetitions" || arg == "--seed" || arg == "--out" ||
               arg == "--name" || arg == "--experiment-id" || arg == "--max-size" ||
               arg == "--stride" || arg == "--backend" || arg == "--vulkan-device" ||
               arg == "--accumulators") {
      const std::string key = (arg == "--experiment-id") ? "experiment_id"
                              : (arg == "--max-size")    ? "max_size"
                              : (arg == "--vulkan-device") ? "vulkan_device"
                                                           : arg.substr(2);
      overrides.emplace_back(key, next_value(arg));
    } else if (arg == "--sweep") {
      options.sweep = true;
      options.sweep_sizes = parse_size_list(next_value(arg));
    } else if (arg == "--sweep-preset") {
      options.sweep = true;
      options.sweep_skip_over_budget = true;
      options.sweep_preset = next_value(arg);
    } else if (arg.rfind("--", 0) == 0 && arg.size() > 2) {
      // Generic `--key value` / `--key=value` form: apply_kv owns the key list, so
      // unknown keys produce one message that names every valid key.
      const auto eq = arg.find('=');
      if (eq != std::string::npos) {
        overrides.emplace_back(arg.substr(2, eq - 2), arg.substr(eq + 1));
      } else {
        overrides.emplace_back(arg.substr(2), next_value(arg));
      }
    } else {
      throw Error(ErrorCode::Usage,
                  "unexpected argument '" + arg +
                      "' (try 'uma-bench cpu --workload <name>' or --help)");
    }
  }

  if (options.want_help || options.want_version || options.want_list_backends ||
      options.want_print_hardware) {
    return options;  // informational modes: no config resolution needed
  }

  if (!config_path.empty()) load_config_file(options.config, config_path);
  for (const auto& [key, value] : overrides) apply_kv(options.config, key, value);
  validate(options.config);
  return options;
}

int dispatch_cli(const CliOptions& options) {
  if (options.want_help) {
    std::printf("%s", usage_text().c_str());
    return 0;
  }
  if (options.want_version) {
    std::printf("uma-bench %s\n", build::kProjectVersion);
    std::printf("build type : %s\n", build::kBuildType);
    std::printf("compiler   : %s\n", build::kCompiler);
    std::printf("flags      : %s\n", build::kCxxFlags);
    std::printf("march      : %s (explicit, never 'native')\n", build::kMarch);
    std::printf("vulkan     : %s (shader compiler: %s)\n",
                build::kHaveVulkan ? "built in" : "not built", build::kVulkanShaderCompiler);
    return 0;
  }
  if (options.want_list_backends) {
    std::printf("%s", describe_backends().c_str());
    return 0;
  }
  if (options.want_print_hardware) {
    std::printf("%s", describe_hardware().c_str());
    return 0;
  }
  if (options.kv_mode) {
    // --selectivity is the single-run form of --sweep-selectivity; both resolve to
    // k = max(1, round(selectivity * blocks)) inside the spec.
    kv::Spec spec = options.kv_spec;
    spec.backend = options.kv_backend;
    if (options.kv_selectivity_given) spec.selectivity = options.kv_selectivity;
    if (options.dry_run) {
      if (options.kv_sweep) {
        std::printf("sweep tokens      : ");
        for (const auto tokens : options.kv_sweep_tokens) {
          std::printf("%llu ", static_cast<unsigned long long>(tokens));
        }
        std::printf("\nsweep selectivity : ");
        for (const double sel : options.kv_sweep_selectivity) std::printf("%.4g ", sel);
        std::printf("\n");
      }
      std::printf("%s", kv::describe_spec(spec).c_str());
      return 0;
    }
    if (options.kv_sweep) {
      kv::KvSweepPlan plan;
      plan.base = spec;
      plan.tokens = options.kv_sweep_tokens;
      plan.selectivities = options.kv_sweep_selectivity;
      plan.out_dir = options.kv_out_dir;
      plan.force = options.kv_force;
      return kv::run_kv_sweep(plan);
    }
    return kv::run_kv_experiment(spec, options.kv_out_dir, options.kv_force);
  }
  if (options.contention_mode) {
    if (options.dry_run) {
      std::printf("%s", describe_contention_plan(options.contention).c_str());
      std::printf("conditions    = cpu_only%s\n",
                  options.contention.include_gpu ? ", gpu_only, concurrent" : " (gpu disabled)");
      for (const auto& w : options.contention.cpu.warnings) {
        std::printf("warning       : %s\n", w.c_str());
      }
      return 0;
    }
    return run_contention(options.contention);
  }
  if (options.dry_run) {
    std::printf("%s", describe_config(options.config).c_str());
    if (options.sweep) {
      const auto sizes = options.sweep_preset.empty()
                             ? options.sweep_sizes
                             : sweep_preset_sizes(options.sweep_preset, options.config.stride_bytes,
                                                  options.config.max_size_bytes);
      std::printf("sweep        = ");
      for (const auto size : sizes) std::printf("%s ", human_bytes(size).c_str());
      std::printf("\n");
    }
    return 0;
  }

  if (options.sweep) {
    const auto sizes = options.sweep_preset.empty()
                           ? options.sweep_sizes
                           : sweep_preset_sizes(options.sweep_preset, options.config.stride_bytes,
                                                options.config.max_size_bytes);
    return run_sweep(options.config, sizes, options.sweep_skip_over_budget);
  }
  return run_experiment(options.config);
}

}  // namespace umb
