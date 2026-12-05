#include "umembench/thermal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "umembench/hardware.h"
#include "umembench/timing.h"

#include <chrono>
#include <numeric>

namespace fs = std::filesystem;

namespace umb {
namespace {

std::string read1(const std::string& path) { return read_small_file(path); }

double to_double(const std::string& text) {
  if (text.empty()) return 0.0;
  try {
    return std::stod(text);
  } catch (const std::exception&) {
    return 0.0;
  }
}

/// hwmon chips are named; find the one whose `name` matches, then read temp inputs.
bool hwmon_by_name(const std::string& name, fs::path* out) {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/class/hwmon", ec)) {
    if (read1(entry.path().string() + "/name") == name) {
      *out = entry.path();
      return true;
    }
  }
  return false;
}

double hwmon_temp_c(const fs::path& chip, const std::string& label) {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(chip, ec)) {
    const std::string file = entry.path().filename().string();
    if (file.rfind("temp", 0) != 0 || file.find("_input") == std::string::npos) continue;
    if (!label.empty()) {
      const std::string lbl = read1(entry.path().string().substr(0, entry.path().string().size() - 6) + "_label");
      if (lbl != label) continue;
    }
    const double milli = to_double(read1(entry.path().string()));
    if (milli != 0.0) return milli / 1000.0;
  }
  return 0.0;
}

/// `pp_dpm_sclk` looks like "0: 800Mhz *\n1: 1600Mhz\n". The starred entry is current.
double dpm_current_mhz(const std::string& text) {
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    if (line.find('*') == std::string::npos) continue;
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string rest = line.substr(colon + 1);
    rest.erase(std::remove_if(rest.begin(), rest.end(),
                              [](unsigned char c) { return std::isspace(c) || c == '*'; }),
               rest.end());
    // strip a trailing "Mhz"/"GHz"
    const auto pos = rest.find_first_of("MGmg");
    if (pos != std::string::npos) rest.resize(pos);
    return to_double(rest);
  }
  return 0.0;
}

/// Picks the first RAPL powercap domain that exposes energy_uj and a name containing
/// "package" (per-domain counters stay stable across machines; `intel-rapl:0` is the
/// package on AMD platforms too, since the ACPI interface is named after Intel).
bool find_rapl(std::string* domain, double* energy_uj) {
  std::error_code ec;
  std::vector<fs::path> candidates;
  for (const auto& entry : fs::directory_iterator("/sys/class/powercap", ec)) {
    const std::string path = entry.path().string();
    if (read1(path + "/energy_uj").empty()) continue;
    candidates.push_back(entry.path());
  }
  std::sort(candidates.begin(), candidates.end());
  for (const auto& path : candidates) {
    const std::string name = read1(path.string() + "/name");
    if (name.find("package") == std::string::npos && name.find("psys") == std::string::npos) {
      continue;
    }
    *domain = path.filename().string() + " (" + name + ")";
    *energy_uj = to_double(read1(path.string() + "/energy_uj"));
    return true;
  }
  return false;
}

/// Current iGPU sclk in MHz, or 0 when unreadable. Same discovery rule as
/// sample_thermal(): first drm card that exposes pp_dpm_sclk.
double read_gpu_sclk_mhz() {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("card", 0) != 0 || name.size() <= 4) continue;
    if (!std::isdigit(static_cast<unsigned char>(name[4]))) continue;
    const std::string sclk = read1(entry.path().string() + "/device/pp_dpm_sclk");
    if (sclk.empty()) continue;
    return dpm_current_mhz(sclk);
  }
  return 0.0;
}

double read_cpu_freq_mhz() {
  const std::string khz = read1("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq");
  return khz.empty() ? 0.0 : to_double(khz) / 1000.0;
}

double mean_of(const std::vector<double>& v) {
  return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

}  // namespace

ClockSampler::ClockSampler(int interval_ms) : interval_ms_(std::max(1, interval_ms)) {}
ClockSampler::~ClockSampler() { stop(); }

void ClockSampler::start() {
  if (started_) return;
  started_ = true;
  stop_.store(false);
  thread_ = std::thread([this] { loop(); });
}

void ClockSampler::loop() {
  while (!stop_.load(std::memory_order_relaxed)) {
    const double cpu = read_cpu_freq_mhz();
    const double gpu = read_gpu_sclk_mhz();
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (cpu > 0.0) cpu_mhz_.push_back(cpu);
      if (gpu > 0.0) gpu_mhz_.push_back(gpu);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
  }
}

ClockSampler::Stats ClockSampler::stop() {
  Stats stats;
  if (!started_) return stats;
  stop_.store(true);
  if (thread_.joinable()) thread_.join();
  started_ = false;

  const std::lock_guard<std::mutex> lock(mutex_);
  if (!cpu_mhz_.empty()) {
    stats.samples = static_cast<int>(cpu_mhz_.size());
    stats.cpu_freq_mean_mhz = mean_of(cpu_mhz_);
    stats.cpu_freq_min_mhz = *std::min_element(cpu_mhz_.begin(), cpu_mhz_.end());
    stats.cpu_freq_max_mhz = *std::max_element(cpu_mhz_.begin(), cpu_mhz_.end());
  }
  if (!gpu_mhz_.empty()) {
    stats.has_gpu = true;
    stats.gpu_sclk_mean_mhz = mean_of(gpu_mhz_);
    stats.gpu_sclk_min_mhz = *std::min_element(gpu_mhz_.begin(), gpu_mhz_.end());
    stats.gpu_sclk_max_mhz = *std::max_element(gpu_mhz_.begin(), gpu_mhz_.end());
  }
  return stats;
}

ThermalSample sample_thermal() {
  ThermalSample s;
  s.taken_utc = now_utc_iso8601();

  s.has_rapl = find_rapl(&s.rapl_domain, &s.package_energy_uj);

  // CPU temperature: k10temp (Tctl) is the AMD CPU sensor; fall back to the
  // platform's own "CPU" label (thinkpad hwmon) if k10temp is absent.
  fs::path chip;
  if (hwmon_by_name("k10temp", &chip)) {
    const double t = hwmon_temp_c(chip, "Tctl");
    if (t > 0.0) {
      s.has_cpu_temp = true;
      s.cpu_temp_c = t;
      s.cpu_temp_source = "k10temp Tctl";
    }
  }
  if (!s.has_cpu_temp && hwmon_by_name("thinkpad", &chip)) {
    const double t = hwmon_temp_c(chip, "CPU");
    if (t > 0.0) {
      s.has_cpu_temp = true;
      s.cpu_temp_c = t;
      s.cpu_temp_source = "thinkpad CPU";
    }
  }

  // GPU temperature and power from the amdgpu hwmon chip.
  if (hwmon_by_name("amdgpu", &chip)) {
    const double t = hwmon_temp_c(chip, "edge");
    if (t > 0.0) {
      s.has_gpu_temp = true;
      s.gpu_temp_c = t;
    }
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(chip, ec)) {
      if (entry.path().filename().string() != "power1_average") continue;
      const double uw = to_double(read1(entry.path().string()));
      if (uw != 0.0) {
        s.has_gpu_power = true;
        s.gpu_power_uw = uw;
      }
    }
  }

  // CPU frequency (policy0 is enough: all policies move together on this platform,
  // and the value is recorded as an observation, not as a guarantee).
  const std::string cur_khz = read1("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq");
  if (!cur_khz.empty()) {
    s.has_cpu_freq = true;
    s.cpu_freq_mhz = to_double(cur_khz) / 1000.0;
    s.cpu_freq_min_mhz_max_mhz =
        read1("/sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq") + ".." +
        read1("/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq");
  }

  // GPU clocks / busy from the DRM device. The card number is not assumed: take the
  // first drm card that exposes gpu_busy_percent.
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("card", 0) != 0 || name.size() <= 4) continue;
    if (!std::isdigit(static_cast<unsigned char>(name[4]))) continue;
    const std::string dev = entry.path().string() + "/device/";
    const std::string sclk = read1(dev + "pp_dpm_sclk");
    if (sclk.empty()) continue;
    s.has_gpu_clocks = true;
    s.gpu_sclk_mhz = dpm_current_mhz(sclk);
    s.gpu_mclk_mhz = dpm_current_mhz(read1(dev + "pp_dpm_mclk"));
    const std::string busy = read1(dev + "gpu_busy_percent");
    if (!busy.empty()) {
      s.has_gpu_busy = true;
      s.gpu_busy_percent = to_double(busy);
    }
    break;
  }

  return s;
}

double energy_delta_joules(const ThermalSample& before, const ThermalSample& after) {
  if (!before.has_rapl || !after.has_rapl) return -1.0;
  double delta_uj = after.package_energy_uj - before.package_energy_uj;
  if (delta_uj < 0.0) delta_uj += 4294967296.0;  // 32-bit counter wrap (µJ)
  return delta_uj / 1e6;
}

std::string describe_thermal(const ThermalSample& s) {
  std::ostringstream os;
  os.setf(std::ios::fixed);
  os.precision(1);
  if (s.has_cpu_freq) {
    os << "cpu_freq=" << s.cpu_freq_mhz << " MHz ";
  }
  if (s.has_cpu_temp) {
    os << "cpu_temp=" << s.cpu_temp_c << " C (" << s.cpu_temp_source << ") ";
  }
  if (s.has_gpu_temp) {
    os << "gpu_temp=" << s.gpu_temp_c << " C ";
  }
  if (s.has_gpu_power) {
    os << "gpu_power=" << (s.gpu_power_uw / 1e6) << " W ";
  }
  if (s.has_gpu_clocks) {
    os << "gpu_sclk=" << s.gpu_sclk_mhz << " MHz gpu_mclk=" << s.gpu_mclk_mhz << " MHz ";
  }
  if (s.has_gpu_busy) {
    os << "gpu_busy=" << s.gpu_busy_percent << " % ";
  }
  if (s.has_rapl) {
    os << "package_energy=" << s.package_energy_uj << " uJ (" << s.rapl_domain << ") ";
  }
  std::string out = os.str();
  if (out.empty()) return {};
  out.push_back('\n');
  return out;
}

}  // namespace umb
