#include "umembench/hardware.h"

#include <sched.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "umembench/config.h"

namespace fs = std::filesystem;

namespace umb {
namespace {

std::string trim_copy(std::string s) {
  const auto not_space = [](unsigned char c) { return !std::isspace(c); };
  auto b = std::find_if(s.begin(), s.end(), not_space);
  auto e = std::find_if(s.rbegin(), s.rend(), not_space).base();
  if (b >= e) return {};
  return std::string(b, e);
}

/// First `key` field of /proc/cpuinfo, or "".
std::string cpuinfo_field(const std::string& text, const std::string& key) {
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    if (trim_copy(line.substr(0, colon)) != key) continue;
    return trim_copy(line.substr(colon + 1));
  }
  return {};
}

std::vector<std::string> split_ws(const std::string& text) {
  std::istringstream in(text);
  std::vector<std::string> out;
  for (std::string tok; in >> tok;) out.push_back(tok);
  return out;
}

std::uint64_t to_u64(const std::string& text) {
  if (text.empty()) return 0;
  try {
    return std::stoull(text);
  } catch (const std::exception&) {
    return 0;
  }
}

}  // namespace

std::string read_small_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) return {};
  std::stringstream ss;
  ss << in.rdbuf();
  return trim_copy(ss.str());
}

HardwareSnapshot discover_hardware() {
  HardwareSnapshot hw;

  struct utsname un {};
  if (::uname(&un) == 0) {
    hw.machine = un.machine;
    hw.kernel_release = un.release;
  }
  {
    char host[256] = {0};
    if (::gethostname(host, sizeof(host) - 1) == 0) hw.hostname = host;
  }
  hw.boot_id = read_small_file("/proc/sys/kernel/random/boot_id");
  hw.kernel_cmdline = read_small_file("/proc/cmdline");

  {
    const std::string osr = read_small_file("/etc/os-release");
    std::istringstream in(osr);
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("PRETTY_NAME=", 0) == 0) {
        std::string v = line.substr(12);
        if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
          v = v.substr(1, v.size() - 2);
        }
        hw.os_pretty_name = v;
        break;
      }
    }
  }
  {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
      hw.allowed_cpus = std::to_string(CPU_COUNT(&set));
    }
  }

  // ---- CPU ---------------------------------------------------------------
  const std::string cpuinfo = read_small_file("/proc/cpuinfo");
  hw.cpu.vendor_id = cpuinfo_field(cpuinfo, "vendor_id");
  hw.cpu.model_name = cpuinfo_field(cpuinfo, "model name");
  hw.cpu.family = cpuinfo_field(cpuinfo, "cpu family");
  hw.cpu.model = cpuinfo_field(cpuinfo, "model");
  hw.cpu.stepping = cpuinfo_field(cpuinfo, "stepping");
  hw.cpu.isa_flags = split_ws(cpuinfo_field(cpuinfo, "flags"));
  {
    std::istringstream in(cpuinfo);
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("processor", 0) == 0) ++hw.cpu.logical_cpus;
    }
  }

  // physical cores: unique (package, core) pairs from sysfs topology
  {
    std::set<std::string> cores;
    for (int cpu = 0; cpu < 4096; ++cpu) {
      const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
      const std::string core = read_small_file(base + "core_id");
      if (core.empty()) continue;
      const std::string pkg = read_small_file(base + "physical_package_id");
      cores.insert(pkg + ":" + core);
    }
    hw.cpu.physical_cores = static_cast<int>(cores.size());
    if (hw.cpu.physical_cores > 0 && hw.cpu.logical_cpus > 0) {
      hw.cpu.threads_per_core = hw.cpu.logical_cpus / hw.cpu.physical_cores;
    }
  }

  // cache hierarchy: walk every CPU so that per-CPU and shared caches can be told
  // apart by counting distinct shared_cpu_list masks.
  {
    struct Acc {
      std::string level, type;
      std::uint64_t size = 0, line = 0;
      std::set<std::string> shared;
    };
    std::map<std::string, Acc> by_kind;
    std::error_code ec;
    for (int cpu = 0; cpu < 4096; ++cpu) {
      const std::string cache_root =
          "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache";
      if (!fs::exists(cache_root, ec)) break;  // cpu numbering is contiguous
      for (const auto& entry : fs::directory_iterator(cache_root, ec)) {
        const std::string idx = entry.path().filename().string();
        if (idx.rfind("index", 0) != 0) continue;
        const std::string base = entry.path().string() + "/";
        const std::string level = read_small_file(base + "level");
        const std::string type = read_small_file(base + "type");
        if (level.empty() || type.empty()) continue;
        Acc& a = by_kind[level + "|" + type];
        a.level = level;
        a.type = type;
        if (a.size == 0) {
          try {
            a.size = parse_size(read_small_file(base + "size"), "cache size");
          } catch (const std::exception&) {
            a.size = 0;
          }
          a.line = to_u64(read_small_file(base + "coherency_line_size"));
        }
        const std::string shared = read_small_file(base + "shared_cpu_list");
        if (!shared.empty()) a.shared.insert(shared);
      }
    }
    for (const auto& [key, a] : by_kind) {
      CacheLevel c;
      c.level = "L" + a.level + (a.type == "Data" ? "d" : a.type == "Instruction" ? "i" : "");
      c.type = a.type;
      c.size_bytes = a.size;
      c.coherency_line_bytes = a.line;
      c.shared_cpu_list = *a.shared.begin();
      c.instances = static_cast<int>(a.shared.size());
      hw.cpu.caches.push_back(c);
    }
  }

  {
    const std::string p = "/sys/devices/system/cpu/cpufreq/policy0/";
    hw.cpu.scaling_driver = read_small_file(p + "scaling_driver");
    hw.cpu.scaling_governor = read_small_file(p + "scaling_governor");
    hw.cpu.energy_performance_preference = read_small_file(p + "energy_performance_preference");
    hw.cpu.min_freq_khz = read_small_file(p + "scaling_min_freq");
    hw.cpu.max_freq_khz = read_small_file(p + "scaling_max_freq");
    hw.cpu.cpuinfo_min_freq_khz = read_small_file(p + "cpuinfo_min_freq");
    hw.cpu.cpuinfo_max_freq_khz = read_small_file(p + "cpuinfo_max_freq");
    hw.cpu.boost = read_small_file("/sys/devices/system/cpu/cpufreq/boost");
    hw.cpu.microcode = read_small_file("/sys/devices/system/cpu/cpu0/microcode/version");
  }

  // ---- memory ------------------------------------------------------------
  {
    std::istringstream in(read_small_file("/proc/meminfo"));
    for (std::string line; std::getline(in, line);) {
      const auto colon = line.find(':');
      if (colon == std::string::npos) continue;
      const std::string key = line.substr(0, colon);
      const std::string rest = trim_copy(line.substr(colon + 1));
      std::istringstream fields(rest);
      std::uint64_t kib = 0;
      fields >> kib;
      const std::uint64_t bytes = kib * 1024ull;
      if (key == "MemTotal") hw.memory.total_bytes = bytes;
      else if (key == "MemAvailable") hw.memory.available_bytes = bytes;
      else if (key == "SwapTotal") hw.memory.swap_total_bytes = bytes;
    }
    hw.memory.transparent_hugepage = read_small_file("/sys/kernel/mm/transparent_hugepage/enabled");
    const std::string nodes = read_small_file("/sys/devices/system/node/online");
    hw.memory.numa_nodes = nodes.empty() ? 0 : static_cast<int>(std::count(nodes.begin(), nodes.end(), ',')) + 1;
  }

  // ---- GPU sysfs partition (amdgpu) --------------------------------------
  {
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
      const std::string n = entry.path().filename().string();
      if (n.rfind("card", 0) != 0) continue;
      if (n.size() <= 4) continue;
      if (!std::isdigit(static_cast<unsigned char>(n[4]))) continue;
      names.push_back(n);
    }
    std::sort(names.begin(), names.end());
    for (const auto& n : names) {
      const std::string dev = "/sys/class/drm/" + n + "/device/";
      GpuSysfsCard card;
      card.card = n;
      card.vendor_id = read_small_file(dev + "vendor");
      card.device_id = read_small_file(dev + "device");
      const std::string vram_total = read_small_file(dev + "mem_info_vram_total");
      if (vram_total.empty()) continue;  // not a memory-reporting GPU node
      card.vram_total_bytes = to_u64(vram_total);
      card.vram_used_bytes = to_u64(read_small_file(dev + "mem_info_vram_used"));
      card.gtt_total_bytes = to_u64(read_small_file(dev + "mem_info_gtt_total"));
      card.gtt_used_bytes = to_u64(read_small_file(dev + "mem_info_gtt_used"));
      hw.gpu_cards.push_back(card);
    }
  }

  return hw;
}

}  // namespace umb
