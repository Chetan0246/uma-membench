#include "umembench/config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <thread>

#include "umembench/error.h"

namespace umb {
namespace {

std::string trim(std::string_view s) {
  const auto not_space = [](unsigned char c) { return !std::isspace(c); };
  auto b = std::find_if(s.begin(), s.end(), not_space);
  auto e = std::find_if(s.rbegin(), s.rend(), not_space).base();
  if (b >= e) return {};
  return std::string(b, e);
}

std::string lower(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool to_bool(std::string_view v, std::string_view key) {
  const std::string s = lower(trim(v));
  if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
  if (s == "0" || s == "false" || s == "no" || s == "off") return false;
  throw Error(ErrorCode::Config, "config key '" + std::string(key) +
                                     "' expects a boolean, got '" + std::string(v) + "'");
}

int to_int(std::string_view v, std::string_view key) {
  const std::string s = trim(v);
  try {
    std::size_t pos = 0;
    const int value = std::stoi(s, &pos);
    if (pos != s.size()) throw std::invalid_argument("trailing");
    return value;
  } catch (const std::exception&) {
    throw Error(ErrorCode::Config, "config key '" + std::string(key) +
                                       "' expects an integer, got '" + std::string(v) + "'");
  }
}

void mark_explicit(Config& cfg, const std::string& key) {
  if (std::find(cfg.explicit_keys.begin(), cfg.explicit_keys.end(), key) ==
      cfg.explicit_keys.end()) {
    cfg.explicit_keys.push_back(key);
  }
}

}  // namespace

int Config::effective_threads(int allowed_cpus) const {
  if (threads > 0) return threads;
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int n = std::min(allowed_cpus > 0 ? allowed_cpus : hw, hw);
  return n > 0 ? n : 1;
}

bool Config::explicitly_set(std::string_view key) const {
  return std::find(explicit_keys.begin(), explicit_keys.end(), key) != explicit_keys.end();
}

Config default_config() { return Config{}; }

std::uint64_t element_count(std::uint64_t working_set_bytes, std::uint64_t stride_bytes) {
  if (stride_bytes == 0) return 0;
  return working_set_bytes / stride_bytes;
}

std::uint64_t required_memory_bytes(const Config& cfg) {
  std::uint64_t bytes = cfg.working_set_bytes;
  if (cfg.workload == Workload::StreamCopy) bytes += cfg.working_set_bytes;
  if (workload_is_random(cfg.workload) && cfg.workload != Workload::PointerChase) {
    // one 32-bit slot index per element (the seeded access order)
    bytes += element_count(cfg.working_set_bytes, cfg.stride_bytes) * sizeof(std::uint32_t);
  }
  // Small fixed slack for allocator/metadata overhead. Deliberately not
  // proportional: a large constant would make small working sets un-runnable
  // under a small budget and would inflate the reported requirement.
  return bytes + (64ull << 10);
}

std::vector<std::string_view> valid_keys() {
  return {"name",       "experiment_id", "out",     "backend",   "workload",
          "pattern",    "working_set",   "stride",  "threads",   "warmup",
          "repetitions", "seed",         "max_size", "accumulators", "pin", "gpu_memory", "vulkan_device",
          "allow_software_vulkan", "force"};
}

std::uint64_t parse_size(std::string_view text, std::string_view what) {
  const std::string raw = trim(text);
  if (raw.empty()) {
    throw Error(ErrorCode::Config, std::string(what) + ": empty size value");
  }
  std::size_t pos = 0;
  double number = 0.0;
  try {
    number = std::stod(raw, &pos);
  } catch (const std::exception&) {
    throw Error(ErrorCode::Config,
                std::string(what) + ": cannot parse size '" + raw + "'");
  }
  if (!(number >= 0.0)) {
    throw Error(ErrorCode::Config, std::string(what) + ": size must be >= 0, got '" + raw + "'");
  }
  std::string suffix = lower(trim(std::string_view(raw).substr(pos)));
  double mult = 1.0;
  if (suffix.empty() || suffix == "b" || suffix == "byte" || suffix == "bytes") {
    mult = 1.0;
  } else if (suffix == "k" || suffix == "kb" || suffix == "kib") {
    mult = 1024.0;
  } else if (suffix == "m" || suffix == "mb" || suffix == "mib") {
    mult = 1024.0 * 1024.0;
  } else if (suffix == "g" || suffix == "gb" || suffix == "gib") {
    mult = 1024.0 * 1024.0 * 1024.0;
  } else {
    throw Error(ErrorCode::Config, std::string(what) + ": unknown size suffix '" + suffix +
                                       "' (use B, KiB, MiB, GiB)");
  }
  const double bytes = number * mult;
  if (bytes > 9.2e18) {
    throw Error(ErrorCode::Config, std::string(what) + ": size out of range: '" + raw + "'");
  }
  return static_cast<std::uint64_t>(bytes);
}

std::string human_bytes(std::uint64_t bytes) {
  static const char* units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
  double v = static_cast<double>(bytes);
  int u = 0;
  while (v >= 1024.0 && u < 4) {
    v /= 1024.0;
    ++u;
  }
  std::ostringstream os;
  os.precision(u == 0 ? 0 : 2);
  os << std::fixed << v << ' ' << units[u];
  return os.str();
}

void apply_kv(Config& cfg, std::string_view key_in, std::string_view value_in) {
  std::string key = lower(trim(key_in));
  // Accept the CLI spelling: `--gpu-memory` and `gpu_memory` are the same key.
  std::replace(key.begin(), key.end(), '-', '_');
  const std::string value = trim(value_in);
  if (key.empty()) throw Error(ErrorCode::Config, "empty config key");

  if (key == "name") {
    cfg.name = value;
  } else if (key == "experiment_id") {
    cfg.experiment_id = value;
  } else if (key == "out") {
    cfg.out_dir = value;
  } else if (key == "backend") {
    if (!parse_backend(lower(value), cfg.backend)) {
      throw Error(ErrorCode::Config, "backend must be auto|cpu|vulkan, got '" + value + "'");
    }
  } else if (key == "workload") {
    if (!parse_workload(lower(value), cfg.workload)) {
      std::ostringstream os;
      os << "unknown workload '" << value << "'; valid workloads:";
      for (const Workload w :
           {Workload::SequentialRead, Workload::SequentialWrite, Workload::SequentialRmw,
            Workload::StridedRead, Workload::StridedWrite, Workload::RandomRead,
            Workload::RandomWrite, Workload::PointerChase, Workload::StreamCopy}) {
        os << ' ' << cli_name(w);
      }
      throw Error(ErrorCode::Config, os.str());
    }
  } else if (key == "pattern") {
    if (!parse_pattern(lower(value), cfg.pattern)) {
      throw Error(ErrorCode::Config, "pattern must be sequential|stride|random, got '" + value + "'");
    }
  } else if (key == "working_set") {
    cfg.working_set_bytes = parse_size(value, key);
  } else if (key == "stride") {
    cfg.stride_bytes = parse_size(value, key);
  } else if (key == "threads") {
    cfg.threads = to_int(value, key);
  } else if (key == "warmup") {
    cfg.warmup = to_int(value, key);
  } else if (key == "repetitions") {
    cfg.repetitions = to_int(value, key);
  } else if (key == "seed") {
    cfg.seed = static_cast<std::uint64_t>(parse_size(value, key));
  } else if (key == "max_size") {
    cfg.max_size_bytes = parse_size(value, key);
  } else if (key == "accumulators") {
    cfg.accumulators = to_int(value, key);
  } else if (key == "pin") {
    if (!parse_pin_policy(value, cfg.pin)) {
      throw Error(ErrorCode::Config,
                  "pin must be none|physical|compact, got '" + value + "'");
    }
  } else if (key == "gpu_memory") {
    if (!parse_gpu_memory(value, cfg.gpu_memory)) {
      throw Error(ErrorCode::Config,
                  "gpu_memory must be zero-copy|staged, got '" + value + "'");
    }
  } else if (key == "vulkan_device") {
    cfg.vulkan_device_index = to_int(value, key);
  } else if (key == "allow_software_vulkan") {
    cfg.allow_software_vulkan = to_bool(value, key);
  } else if (key == "force") {
    cfg.force = to_bool(value, key);
  } else {
    std::ostringstream os;
    os << "unknown config key '" << key << "'; valid keys:";
    for (auto k : valid_keys()) os << ' ' << k;
    throw Error(ErrorCode::Config, os.str());
  }
  mark_explicit(cfg, key);
}

void load_config_file(Config& cfg, const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw Error(ErrorCode::Config, "cannot open config file: " + path);
  }
  std::string line;
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const auto hash = line.find_first_of("#;");
    if (hash != std::string::npos) line.resize(hash);
    if (trim(line).empty()) continue;
    const auto eq = line.find('=');
    if (eq == std::string::npos) {
      throw Error(ErrorCode::Config, path + ":" + std::to_string(lineno) +
                                         ": expected 'key = value'");
    }
    try {
      apply_kv(cfg, std::string_view(line).substr(0, eq),
               std::string_view(line).substr(eq + 1));
    } catch (const Error& e) {
      throw Error(e.code(), path + ":" + std::to_string(lineno) + ": " + e.what());
    }
  }
}

void validate(Config& cfg) {
  cfg.warnings.clear();

  if (cfg.name.empty()) cfg.name = "experiment";
  if (cfg.out_dir.empty()) throw Error(ErrorCode::Config, "out directory must not be empty");

  if (cfg.working_set_bytes < 4096) {
    throw Error(ErrorCode::Config,
                "working_set must be >= 4096 bytes (got " +
                    std::to_string(cfg.working_set_bytes) + ")");
  }
  if (cfg.working_set_bytes % kAccessWidthBytes != 0) {
    throw Error(ErrorCode::Config,
                "working_set must be a multiple of " + std::to_string(kAccessWidthBytes) +
                    " bytes, got " + std::to_string(cfg.working_set_bytes));
  }

  // --- stride rules -------------------------------------------------------
  if (!workload_uses_stride(cfg.workload)) {
    if (cfg.explicitly_set("stride") && cfg.stride_bytes != kAccessWidthBytes) {
      std::ostringstream os;
      os << "workload '" << to_string(cfg.workload) << "' is defined as element-stride ("
         << kAccessWidthBytes << " B) access, but stride=" << cfg.stride_bytes
         << " B was requested. Use strided-read/strided-write for stride sweeps,"
         << " random-read/random-write for line-granular random access, or omit --stride.";
      throw Error(ErrorCode::Config, os.str());
    }
    cfg.stride_bytes = kAccessWidthBytes;
  } else {
    // The CPU counts 8-byte elements; the Vulkan kernel reads one 32-bit word per node, so
    // a 4-byte stride is meaningful on the GPU (it is how a coalesced peak is measured).
    const std::uint64_t min_stride =
        (cfg.backend == Backend::Vulkan) ? 4 : kAccessWidthBytes;
    if (cfg.stride_bytes < min_stride || cfg.stride_bytes % min_stride != 0) {
      throw Error(ErrorCode::Config,
                  "stride must be a multiple of " + std::to_string(min_stride) +
                      " bytes for this backend, got " + std::to_string(cfg.stride_bytes));
    }
    if (cfg.working_set_bytes % cfg.stride_bytes != 0) {
      throw Error(ErrorCode::Config,
                  "working_set (" + std::to_string(cfg.working_set_bytes) +
                      ") must be an exact multiple of stride (" + std::to_string(cfg.stride_bytes) +
                      "); round one of them and re-run");
    }
  }

  if (cfg.warmup < 0) throw Error(ErrorCode::Config, "warmup must be >= 0");
  if (cfg.repetitions < 2) {
    throw Error(ErrorCode::Config,
                "repetitions must be >= 2 (a standard deviation needs two samples); the "
                "documented methodology uses 10");
  }
  if (cfg.threads < 0) throw Error(ErrorCode::Config, "threads must be >= 0 (0 = all CPUs)");
  if (cfg.accumulators != 1 && cfg.accumulators != 4) {
    throw Error(ErrorCode::Config,
                "accumulators must be 1 (serial add chain) or 4 (memory-bound); got " +
                    std::to_string(cfg.accumulators));
  }

  // --- pattern is derived from the workload -------------------------------
  const Pattern implied = implied_pattern(cfg.workload);
  if (cfg.explicitly_set("pattern") && cfg.pattern != implied) {
    cfg.warnings.emplace_back(
        std::string("pattern is implied by the workload; requested '") + std::string(to_string(cfg.pattern)) +
        "', using '" + std::string(to_string(implied)) + "'");
  }
  cfg.pattern = implied;

  // --- element/index sanity ----------------------------------------------
  const std::uint64_t elements = element_count(cfg.working_set_bytes, cfg.stride_bytes);
  if (elements == 0) {
    throw Error(ErrorCode::Config, "working_set is smaller than one stride element");
  }
  if (workload_is_random(cfg.workload) && cfg.workload != Workload::PointerChase &&
      elements > 0xFFFFFFFFull) {
    throw Error(ErrorCode::Config,
                "random workloads index with 32-bit slots, so elements must be <= 2^32-1; "
                "reduce working_set or increase stride (elements=" + std::to_string(elements) + ")");
  }
  if (cfg.workload == Workload::PointerChase && elements > 0xFFFFFFFFull) {
    throw Error(ErrorCode::Config,
                "pointer_chase supports at most 2^32-1 chain nodes; reduce working_set or "
                "increase stride (nodes=" + std::to_string(elements) + ")");
  }

  // --- memory policy ------------------------------------------------------
  const std::uint64_t required = required_memory_bytes(cfg);
  if (required > cfg.max_size_bytes) {
    throw Error(ErrorCode::Config,
                "this run requires " + human_bytes(required) + " but the configured memory budget "
                "is " + human_bytes(cfg.max_size_bytes) +
                    " (raise it deliberately with --max-size, e.g. --max-size 4GiB)");
  }

  if (cfg.backend == Backend::Vulkan) {
    if (cfg.workload != Workload::StridedRead && cfg.workload != Workload::SequentialRead) {
      cfg.warnings.emplace_back("the vulkan backend implements read workloads only; this run "
                                "will be refused by the backend");
    }
    if (cfg.threads > 1) {
      cfg.warnings.emplace_back(
          "GPU backend runs a single command queue; threads=" + std::to_string(cfg.threads) +
          " recorded as 1");
    }
  }
}

}  // namespace umb
