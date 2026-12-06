#include "umembench/serialize.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "umembench/error.h"
#include "umembench/stats.h"
#include "umembench/version.h"

namespace umb {
namespace {

void write_atomic(const std::string& path, const std::function<void(std::ostream&)>& produce) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw Error(ErrorCode::Runtime, "cannot open for writing: " + tmp);
    produce(out);
    out.flush();
    if (!out) throw Error(ErrorCode::Runtime, "write failed: " + tmp);
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    throw Error(ErrorCode::Runtime, "cannot rename " + tmp + " -> " + path);
  }
}

std::string csv_escape(const std::string& s) {
  if (s.find_first_of(",\"\n\r") == std::string::npos) return s;
  std::string out = "\"";
  for (char c : s) {
    if (c == '"') out += "\"\"";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}

std::string csv_num(double v) {
  if (!std::isfinite(v)) return {};
  char buf[64];
  // 17 significant digits round-trips an IEEE double.
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

// (backend, thread_id, metric, unit): a concurrent run has two streams in one file,
// so the backend is part of the group key, not a property of the whole experiment.
using GroupKey = std::tuple<std::string, int, std::string, std::string>;

std::map<GroupKey, std::vector<double>> group_measured(const RunOutcome& outcome) {
  std::map<GroupKey, std::vector<double>> groups;
  for (const auto& rec : outcome.records) {
    if (rec.phase != Phase::Measured) continue;
    for (const auto& m : rec.metrics) {
      groups[GroupKey{std::string(to_string(rec.backend)), rec.thread_id, m.metric, m.unit}]
          .push_back(m.value);
    }
  }
  return groups;
}

}  // namespace

// ---------------------------------------------------------------------------
// JsonWriter
// ---------------------------------------------------------------------------
JsonWriter::JsonWriter(std::ostream& out, int indent) : out_(out), indent_(indent) {}

std::string JsonWriter::quote(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return out;
}

void JsonWriter::indent_newline() {
  out_ << '\n' << std::string(static_cast<std::size_t>(depth_) * static_cast<std::size_t>(indent_), ' ');
}

void JsonWriter::prefix(std::string_view key) {
  if (depth_ > 0) {
    if (!first_in_container_.back()) out_ << ',';
    indent_newline();
    first_in_container_.back() = false;
  }
  if (!key.empty()) out_ << quote(key) << ": ";
}

void JsonWriter::open(std::string_view key, char bracket) {
  prefix(key);
  out_ << bracket;
  ++depth_;
  first_in_container_.push_back(true);
}

void JsonWriter::close(char bracket) {
  --depth_;
  if (!first_in_container_.back()) {
    out_ << '\n' << std::string(static_cast<std::size_t>(depth_) * static_cast<std::size_t>(indent_), ' ');
  }
  out_ << bracket;
  first_in_container_.pop_back();
}

void JsonWriter::begin_object(std::string_view key) { open(key, '{'); }
void JsonWriter::end_object() { close('}'); }
void JsonWriter::begin_array(std::string_view key) { open(key, '['); }
void JsonWriter::end_array() { close(']'); }

void JsonWriter::field_str(std::string_view key, std::string_view value) {
  prefix(key);
  out_ << quote(value);
}
void JsonWriter::field_int(std::string_view key, long long value) {
  prefix(key);
  out_ << value;
}
void JsonWriter::field_uint(std::string_view key, unsigned long long value) {
  prefix(key);
  out_ << value;
}
void JsonWriter::field_num(std::string_view key, double value) {
  prefix(key);
  if (!std::isfinite(value)) {
    out_ << "null";
    return;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", value);
  out_ << buf;
}
void JsonWriter::field_bool(std::string_view key, bool value) {
  prefix(key);
  out_ << (value ? "true" : "false");
}
void JsonWriter::field_null(std::string_view key) {
  prefix(key);
  out_ << "null";
}

void JsonWriter::element_str(std::string_view value) {
  prefix({});
  out_ << quote(value);
}
void JsonWriter::element_uint(unsigned long long value) {
  prefix({});
  out_ << value;
}

// ---------------------------------------------------------------------------
// Result files
// ---------------------------------------------------------------------------
std::vector<std::pair<std::string, std::string>> metrics_of(const RunOutcome& outcome) {
  std::vector<std::pair<std::string, std::string>> out;
  for (const auto& rec : outcome.records) {
    for (const auto& m : rec.metrics) {
      const std::pair<std::string, std::string> key{m.metric, m.unit};
      bool seen = false;
      for (const auto& existing : out) {
        if (existing == key) {
          seen = true;
          break;
        }
      }
      if (!seen) out.push_back(key);
    }
  }
  return out;
}

namespace {

void write_raw_csv(std::ostream& out, const Config& cfg, const RunOutcome& outcome) {
  out << "experiment_id,timestamp_utc,phase,run_index,thread_id,backend,workload,pattern,"
         "working_set_bytes,stride_bytes,threads,metric,value,unit\n";
  for (const auto& rec : outcome.records) {
    for (const auto& m : rec.metrics) {
      out << csv_escape(outcome.experiment_id) << ',' << csv_escape(outcome.started_utc) << ','
          << to_string(rec.phase) << ',' << rec.run_index << ',' << rec.thread_id << ','
          << to_string(rec.backend) << ',' << to_string(cfg.workload) << ','
          << to_string(cfg.pattern) << ',' << cfg.working_set_bytes << ',' << cfg.stride_bytes << ','
          << outcome.threads << ',' << csv_escape(m.metric) << ',' << csv_num(m.value) << ','
          << csv_escape(m.unit) << '\n';
    }
  }
}

void write_summary_csv(std::ostream& out, const Config& cfg, const RunOutcome& outcome) {
  out << "experiment_id,backend,workload,scope,thread_id,metric,unit,n,mean,median,stdev,min,max,"
         "p05,p95,p99,cv,outliers\n";
  for (const auto& [key, values] : group_measured(outcome)) {
    const auto& [backend, thread_id, metric, unit] = key;
    const Summary s = summarize(values);
    out << csv_escape(outcome.experiment_id) << ',' << backend << ','
        << to_string(cfg.workload) << ',' << (thread_id < 0 ? "aggregate" : "thread") << ','
        << thread_id << ',' << csv_escape(metric) << ',' << csv_escape(unit) << ',' << s.n << ','
        << csv_num(s.mean) << ',' << csv_num(s.median) << ',' << csv_num(s.stdev) << ','
        << csv_num(s.min) << ',' << csv_num(s.max) << ',' << csv_num(s.p05) << ','
        << csv_num(s.p95) << ',' << csv_num(s.p99) << ',' << csv_num(s.cv) << ',' << s.outliers
        << '\n';
  }
}

void write_metadata(std::ostream& out, const Config& cfg, const HardwareSnapshot& hw,
                    const RunOutcome& outcome) {
  JsonWriter j(out);

  j.begin_object();

  j.begin_object("schema");
  j.field_str("name", "uma-membench/metadata");
  j.field_str("version", "1.6");
  j.field_str("generator", "uma-bench");
  j.end_object();

  j.begin_object("experiment");
  j.field_str("id", outcome.experiment_id);
  j.field_str("name", cfg.name);
  j.field_str("started_utc", outcome.started_utc);
  j.field_str("finished_utc", outcome.finished_utc);
  j.field_num("wall_seconds", outcome.wall_seconds);
  j.field_uint("seed", cfg.seed);
  j.field_str("status", "complete");
  j.end_object();

  j.begin_object("hardware");
  j.field_str("hostname", hw.hostname);
  j.field_str("machine", hw.machine);
  j.field_str("os", hw.os_pretty_name);
  j.field_str("kernel", hw.kernel_release);
  j.field_str("boot_id", hw.boot_id);
  j.field_str("kernel_cmdline", hw.kernel_cmdline);
  j.field_str("allowed_cpus", hw.allowed_cpus);
  j.begin_object("cpu");
  j.field_str("vendor_id", hw.cpu.vendor_id);
  j.field_str("model_name", hw.cpu.model_name);
  j.field_str("family", hw.cpu.family);
  j.field_str("model", hw.cpu.model);
  j.field_str("stepping", hw.cpu.stepping);
  j.field_int("logical_cpus", hw.cpu.logical_cpus);
  j.field_int("physical_cores", hw.cpu.physical_cores);
  j.field_int("threads_per_core", hw.cpu.threads_per_core);
  j.field_str("scaling_driver", hw.cpu.scaling_driver);
  j.field_str("scaling_governor", hw.cpu.scaling_governor);
  j.field_str("energy_performance_preference", hw.cpu.energy_performance_preference);
  j.field_str("boost", hw.cpu.boost);
  j.field_str("min_freq_khz", hw.cpu.min_freq_khz);
  j.field_str("max_freq_khz", hw.cpu.max_freq_khz);
  j.field_str("cpuinfo_min_freq_khz", hw.cpu.cpuinfo_min_freq_khz);
  j.field_str("cpuinfo_max_freq_khz", hw.cpu.cpuinfo_max_freq_khz);
  j.field_str("microcode", hw.cpu.microcode);
  j.begin_array("caches");
  for (const auto& c : hw.cpu.caches) {
    j.begin_object();
    j.field_str("level", c.level);
    j.field_str("type", c.type);
    j.field_uint("size_bytes", c.size_bytes);
    j.field_uint("coherency_line_bytes", c.coherency_line_bytes);
    j.field_str("shared_cpu_list", c.shared_cpu_list);
    j.field_int("instances", c.instances);
    j.end_object();
  }
  j.end_array();
  j.begin_array("isa_flags");
  for (const auto& f : hw.cpu.isa_flags) j.element_str(f);
  j.end_array();
  j.end_object();  // cpu

  j.begin_object("memory");
  j.field_uint("total_bytes", hw.memory.total_bytes);
  j.field_uint("available_bytes", hw.memory.available_bytes);
  j.field_uint("swap_total_bytes", hw.memory.swap_total_bytes);
  j.field_str("transparent_hugepage", hw.memory.transparent_hugepage);
  j.field_int("numa_nodes", hw.memory.numa_nodes);
  j.end_object();

  j.begin_array("gpu_sysfs_cards");
  for (const auto& c : hw.gpu_cards) {
    j.begin_object();
    j.field_str("card", c.card);
    j.field_str("vendor_id", c.vendor_id);
    j.field_str("device_id", c.device_id);
    j.field_uint("vram_total_bytes", c.vram_total_bytes);
    j.field_uint("vram_used_bytes", c.vram_used_bytes);
    j.field_uint("gtt_total_bytes", c.gtt_total_bytes);
    j.field_uint("gtt_used_bytes", c.gtt_used_bytes);
    j.end_object();
  }
  j.end_array();
  j.end_object();  // hardware

  j.begin_object("software");
  j.field_str("umembench_version", build::kProjectVersion);
  j.field_str("build_type", build::kBuildType);
  j.field_str("compiler", build::kCompiler);
  j.field_str("cxx_flags", build::kCxxFlags);
  j.field_str("march", build::kMarch);
  j.field_str("vulkan_shader_compiler", build::kVulkanShaderCompiler);
  j.field_bool("have_vulkan", build::kHaveVulkan);
  j.end_object();

  j.begin_object("backend");
  j.field_str("requested", to_string(cfg.backend));
  j.field_str("selected", to_string(outcome.backend_used));
  j.field_int("threads", outcome.threads);
  j.field_str("threads_note", outcome.threads_note);
  j.field_str("detail", outcome.backend_detail);
  j.begin_array("probes");
  for (const auto& [name, status] : outcome.probes) {
    j.begin_object();
    j.field_str("backend", name);
    j.field_bool("available", status.available);
    j.field_str("detail", status.detail);
    j.end_object();
  }
  j.end_array();
  j.end_object();

  j.begin_object("gpu");
  j.field_str("api", outcome.gpu.api);
  j.field_bool("loader_available", outcome.gpu.loader_available);
  j.field_bool("device_found", outcome.gpu.device_found);
  j.field_str("reason", outcome.gpu.reason);
  j.field_str("device_name", outcome.gpu.device_name);
  j.field_str("device_type", outcome.gpu.device_type);
  j.field_str("driver_name", outcome.gpu.driver_name);
  j.field_str("driver_info", outcome.gpu.driver_info);
  j.field_str("driver_version", outcome.gpu.driver_version);
  j.field_str("api_version", outcome.gpu.api_version);
  j.field_bool("timestamp_supported", outcome.gpu.timestamp_supported);
  j.field_num("timestamp_period_ns", outcome.gpu.timestamp_period_ns);
  j.field_uint("timestamp_valid_bits", outcome.gpu.timestamp_valid_bits);
  j.field_str("memory_mode", outcome.gpu.memory_mode);
  j.field_str("memory_type_flags", outcome.gpu.memory_type_flags);
  j.field_uint("heap_index", outcome.gpu.heap_index);
  j.field_int("selected_index", outcome.gpu.selected_index);
  j.field_uint("largest_heap_bytes", outcome.gpu.largest_heap_bytes);
  j.field_bool("device_local_host_visible", outcome.gpu.device_local_host_visible);
  j.field_uint("device_local_host_visible_bytes", outcome.gpu.device_local_host_visible_bytes);
  j.begin_array("notes");
  for (const auto& n : outcome.gpu.notes) j.element_str(n);
  j.end_array();
  j.end_object();

  j.begin_object("workload");
  j.field_str("name", to_string(cfg.workload));
  j.field_str("cli_name", cli_name(cfg.workload));
  j.field_str("pattern", to_string(cfg.pattern));
  j.field_uint("working_set_bytes", cfg.working_set_bytes);
  j.field_str("working_set_human", human_bytes(cfg.working_set_bytes));
  j.field_uint("stride_bytes", cfg.stride_bytes);
  j.field_uint("elements", outcome.elements);
  j.field_uint("inner_passes_per_repetition", outcome.inner_passes);
  j.field_int("read_accumulators", outcome.accumulators);
  j.field_uint("bytes_transferred_per_pass", outcome.bytes_per_pass);
  j.field_str("bytes_transferred_definition",
              transfer_definition_for(cfg.workload, outcome.backend_used));
  j.field_int("threads", outcome.threads);
  j.field_int("warmup_repetitions", cfg.warmup);
  j.field_int("measured_repetitions", cfg.repetitions);
  j.field_uint("buffer_alignment_bytes", 4096);
  j.field_uint("seed", cfg.seed);
  j.field_uint("memory_required_bytes", outcome.memory_required_bytes);
  j.field_uint("memory_budget_bytes", outcome.memory_budget_bytes);
  j.field_uint("memory_available_bytes", outcome.memory_available_bytes);
  j.end_object();

  j.begin_object("measurements");
  j.field_str("raw_csv", "raw.csv");
  j.field_str("summary_csv", "summary.csv");
  j.field_uint("raw_rows", outcome.records.size());
  j.begin_array("metrics");
  for (const auto& [metric, unit] : metrics_of(outcome)) {
    j.begin_object();
    j.field_str("name", metric);
    j.field_str("unit", unit);
    j.end_object();
  }
  j.end_array();
  j.end_object();

  j.begin_array("summary");
  for (const auto& [key, values] : group_measured(outcome)) {
    const auto& [backend, thread_id, metric, unit] = key;
    const Summary s = summarize(values);
    j.begin_object();
    j.field_str("backend", backend);
    j.field_str("metric", metric);
    j.field_str("unit", unit);
    j.field_str("scope", thread_id < 0 ? "aggregate" : "thread");
    j.field_int("thread_id", thread_id);
    j.field_uint("n", s.n);
    j.field_num("mean", s.mean);
    j.field_num("median", s.median);
    j.field_num("stdev", s.stdev);
    j.field_num("min", s.min);
    j.field_num("max", s.max);
    j.field_num("p05", s.p05);
    j.field_num("p95", s.p95);
    j.field_num("p99", s.p99);
    j.field_num("cv", s.cv);
    j.field_uint("outliers", s.outliers);
    j.end_object();
  }
  j.end_array();

  if (outcome.has_cpu_pin) {
    j.begin_object("cpu_pin");
    j.field_str("policy", outcome.cpu_pin.policy);
    j.field_str("source", outcome.cpu_pin.source);
    j.begin_array("requested");
    for (const int cpu : outcome.cpu_pin.requested) j.element_uint(static_cast<unsigned>(cpu));
    j.end_array();
    j.begin_array("observed");
    for (const int cpu : outcome.cpu_pin.observed) {
      if (cpu >= 0) j.element_uint(static_cast<unsigned>(cpu));
    }
    j.end_array();
    j.end_object();
  }

  if (outcome.has_thermal) {
    const auto thermal_block = [&j](std::string_view name, const ThermalSample& t) {
      j.begin_object(name);
      j.field_str("taken_utc", t.taken_utc);
      j.field_bool("has_cpu_freq", t.has_cpu_freq);
      j.field_num("cpu_freq_mhz", t.cpu_freq_mhz);
      j.field_str("cpu_freq_limits_khz", t.cpu_freq_min_mhz_max_mhz);
      j.field_bool("has_cpu_temp", t.has_cpu_temp);
      j.field_num("cpu_temp_c", t.cpu_temp_c);
      j.field_str("cpu_temp_source", t.cpu_temp_source);
      j.field_bool("has_gpu_temp", t.has_gpu_temp);
      j.field_num("gpu_temp_c", t.gpu_temp_c);
      j.field_bool("has_gpu_power", t.has_gpu_power);
      j.field_num("gpu_power_uw", t.gpu_power_uw);
      j.field_bool("has_gpu_clocks", t.has_gpu_clocks);
      j.field_num("gpu_sclk_mhz", t.gpu_sclk_mhz);
      j.field_num("gpu_mclk_mhz", t.gpu_mclk_mhz);
      j.field_bool("has_gpu_busy", t.has_gpu_busy);
      j.field_num("gpu_busy_percent", t.gpu_busy_percent);
      j.field_bool("has_rapl", t.has_rapl);
      j.field_num("package_energy_uj", t.package_energy_uj);
      j.field_str("rapl_domain", t.rapl_domain);
      j.end_object();
    };
    j.begin_object("thermal");
    j.field_str("note", "point samples around the measured window; not a continuous trace");
    thermal_block("before", outcome.thermal_before);
    thermal_block("after", outcome.thermal_after);
    j.field_num("run_energy_joules", outcome.run_energy_joules);
    j.end_object();
  }

  if (outcome.has_kv) {
    const KvInfo& k = outcome.kv;
    j.begin_object("kv");
    j.field_str("op", k.op);
    j.field_str("dtype", k.dtype);
    j.field_str("access", k.access);
    j.field_str("fp16_conv", k.fp16_conv);
    j.begin_object("geometry");
    j.field_uint("tokens", k.tokens);
    j.field_uint("layers", k.layers);
    j.field_uint("kv_heads", k.kv_heads);
    j.field_uint("head_dim", k.head_dim);
    j.field_uint("block_tokens", k.block_tokens);
    j.field_uint("blocks", k.blocks);
    j.field_uint("blocks_per_layer", k.blocks_per_layer);
    j.field_uint("elements", k.elements);
    j.field_uint("elements_per_block", k.elements_per_block);
    j.field_uint("block_bytes", k.block_bytes);
    j.field_uint("pool_bytes", k.pool_bytes);
    j.field_uint("metadata_bytes", k.metadata_bytes);
    j.end_object();
    j.begin_object("selection");
    j.field_uint("selected_blocks", k.selected_blocks);
    j.field_num("selection_ratio", k.selection_ratio);
    j.field_uint("stride_blocks", k.stride_blocks);
    j.end_object();
    j.begin_object("traffic");
    j.field_uint("useful_bytes", k.useful_bytes);
    j.field_uint("total_traffic_bytes", k.total_traffic_bytes);
    j.field_str("definition", k.traffic_definition);
    j.end_object();
    j.begin_object("validation");
    j.field_bool("enabled", k.validation_enabled);
    j.field_str("result", k.reference_result);
    j.field_num("reference_ms", k.reference_ms);
    j.field_num("verify_ms", k.verify_ms);
    j.end_object();
    j.field_num("selection_prep_ms", k.selection_prep_ms);
    j.end_object();
  }

  if (outcome.has_contention) {
    const ContentionInfo& c = outcome.contention;
    j.begin_object("contention");
    j.field_str("mode", c.mode);
    j.field_str("scenario", c.scenario);
    j.field_int("set_index", c.set_index);
    j.field_int("order_index", c.order_index);
    j.field_int("streams", c.streams);
    j.begin_object("synchronisation");
    j.field_str("mechanism", c.sync_mechanism);
    j.field_num("warmup_wait_us", c.sync_warmup_wait_us);
    j.field_num("measured_skew_us", c.sync_measured_skew_us);
    j.end_object();
    j.begin_object("cpu");
    j.field_str("workload", c.cpu_workload);
    j.field_int("threads", c.cpu_threads);
    j.field_uint("working_set_bytes", c.cpu_working_set_bytes);
    j.field_uint("stride_bytes", c.cpu_stride_bytes);
    j.field_str("baseline_experiment_id", c.cpu_baseline_id);
    j.end_object();
    j.begin_object("gpu");
    j.field_str("workload", c.gpu_workload);
    j.field_uint("working_set_bytes", c.gpu_working_set_bytes);
    j.field_uint("stride_bytes", c.gpu_stride_bytes);
    j.field_str("baseline_experiment_id", c.gpu_baseline_id);
    j.end_object();
    j.field_int("cooldown_ms", c.cooldown_ms);
    j.field_int("sets", c.sets);
    j.field_bool("randomized_order", c.randomize_order);
    j.field_uint("order_seed", c.order_seed);
    if (!c.primary_stream.empty()) {
      j.field_str("primary_stream", c.primary_stream);
      j.field_str("secondary_stream", c.secondary_stream);
    }
    if (!c.kv_op.empty()) {
      j.begin_object("kv");
      j.field_str("op", c.kv_op);
      j.field_str("backend", c.kv_backend);
      j.field_str("profile", c.kv_profile);
      j.field_uint("tokens", c.kv_tokens);
      j.field_uint("pool_bytes", c.kv_pool_bytes);
      j.field_uint("selected_blocks", c.kv_selected_blocks);
      j.field_num("selectivity", c.kv_selectivity);
      j.field_str("reference_result", c.kv_reference_result);
      j.end_object();
    }
    j.field_num("run_energy_joules", c.run_energy_joules);
    j.begin_object("clocks_during_measured_window");
    j.field_int("samples", c.clock_samples);
    j.field_str("sampler", "cpufreq policy0 scaling_cur_freq + pp_dpm_sclk every ~2 ms");
    j.field_num("cpu_freq_mean_mhz", c.cpu_freq_measured_mean_mhz);
    j.field_num("cpu_freq_min_mhz", c.cpu_freq_measured_min_mhz);
    j.field_num("cpu_freq_max_mhz", c.cpu_freq_measured_max_mhz);
    j.field_bool("has_gpu_clock_samples", c.has_gpu_clock_samples);
    j.field_num("gpu_sclk_mean_mhz", c.gpu_sclk_measured_mean_mhz);
    j.field_num("gpu_sclk_min_mhz", c.gpu_sclk_measured_min_mhz);
    j.field_num("gpu_sclk_max_mhz", c.gpu_sclk_measured_max_mhz);
    j.end_object();

    const auto contention_thermal = [&j](std::string_view name, const ThermalSample& t) {
      j.begin_object(name);
      j.field_str("taken_utc", t.taken_utc);
      j.field_bool("has_cpu_freq", t.has_cpu_freq);
      j.field_num("cpu_freq_mhz", t.cpu_freq_mhz);
      j.field_bool("has_cpu_temp", t.has_cpu_temp);
      j.field_num("cpu_temp_c", t.cpu_temp_c);
      j.field_bool("has_gpu_temp", t.has_gpu_temp);
      j.field_num("gpu_temp_c", t.gpu_temp_c);
      j.field_bool("has_gpu_clocks", t.has_gpu_clocks);
      j.field_num("gpu_sclk_mhz", t.gpu_sclk_mhz);
      j.end_object();
    };
    contention_thermal("thermal_before", c.thermal_before);
    contention_thermal("thermal_measured_start", c.thermal_measured_start);
    contention_thermal("thermal_after", c.thermal_after);
    j.end_object();
  }

  j.begin_array("notes");
  for (const auto& n : outcome.notes) j.element_str(n);
  for (const auto& w : cfg.warnings) j.element_str("warning: " + w);
  j.end_array();

  j.end_object();
  out << '\n';
}

}  // namespace

void write_results(const std::string& dir, const Config& cfg, const HardwareSnapshot& hw,
                   const RunOutcome& outcome) {
  write_atomic(dir + "/raw.csv", [&](std::ostream& os) { write_raw_csv(os, cfg, outcome); });
  write_atomic(dir + "/summary.csv", [&](std::ostream& os) { write_summary_csv(os, cfg, outcome); });
  // Written last: its presence is the "this experiment completed" marker.
  write_atomic(dir + "/metadata.json",
               [&](std::ostream& os) { write_metadata(os, cfg, hw, outcome); });
}

void write_sweep_summary(const std::string& path, const std::vector<SweepRow>& rows) {
  // Merge with an existing file so several sweeps can share one output directory
  // (running a second sweep must not silently discard the first one's index).
  // Rows are matched on experiment_id, which is the first CSV field and is always
  // sanitised, so it can never contain a comma.
  std::vector<std::string> kept;
  {
    std::ifstream existing(path);
    std::string line;
    bool header_seen = false;
    std::set<std::string> new_ids;
    for (const auto& row : rows) new_ids.insert(row.experiment_id);
    while (std::getline(existing, line)) {
      if (line.empty()) continue;
      if (!header_seen) {
        header_seen = true;
        continue;
      }
      const std::string id = line.substr(0, line.find(','));
      if (new_ids.count(id) == 0) kept.push_back(line);
    }
  }

  write_atomic(path, [&](std::ostream& out) {
    out << "experiment_id,workload,working_set_bytes,stride_bytes,threads,metric,unit,n,median,"
           "mean,stdev,min,max,p05,p95,p99,cv,outliers\n";
    for (const auto& line : kept) out << line << '\n';
    for (const auto& row : rows) {
      out << csv_escape(row.experiment_id) << ',' << csv_escape(row.workload) << ','
          << row.working_set_bytes << ',' << row.stride_bytes << ',' << row.threads << ','
          << csv_escape(row.metric) << ',' << csv_escape(row.unit) << ',' << row.summary.n << ','
          << csv_num(row.summary.median) << ',' << csv_num(row.summary.mean) << ','
          << csv_num(row.summary.stdev) << ',' << csv_num(row.summary.min) << ','
          << csv_num(row.summary.max) << ',' << csv_num(row.summary.p05) << ','
          << csv_num(row.summary.p95) << ',' << csv_num(row.summary.p99) << ','
          << csv_num(row.summary.cv) << ',' << row.summary.outliers << '\n';
    }
  });
}

}  // namespace umb
