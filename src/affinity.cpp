#include "umembench/affinity.h"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "umembench/error.h"
#include "umembench/hardware.h"

namespace fs = std::filesystem;

namespace umb {
namespace {

/// Expands a sysfs list like "0-3,6,8-9" into individual CPU numbers.
std::vector<int> expand_cpu_list(const std::string& text) {
  std::vector<int> cpus;
  std::stringstream in(text);
  std::string token;
  while (std::getline(in, token, ',')) {
    const auto dash = token.find('-');
    try {
      if (dash == std::string::npos) {
        if (!token.empty()) cpus.push_back(std::stoi(token));
      } else {
        const int first = std::stoi(token.substr(0, dash));
        const int last = std::stoi(token.substr(dash + 1));
        for (int cpu = first; cpu <= last; ++cpu) cpus.push_back(cpu);
      }
    } catch (const std::exception&) {
      // A malformed entry is ignored; the caller falls back to compact order.
    }
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

}  // namespace

std::string_view to_string(PinPolicy policy) {
  switch (policy) {
    case PinPolicy::None: return "none";
    case PinPolicy::Physical: return "physical";
    case PinPolicy::Compact: return "compact";
  }
  return "unknown";
}

bool parse_pin_policy(std::string_view text, PinPolicy& out) {
  std::string value;
  for (char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    if (!std::isspace(c)) value.push_back(static_cast<char>(std::tolower(c)));
  }
  if (value.empty() || value == "none" || value == "off" || value == "0") {
    out = PinPolicy::None;
    return true;
  }
  if (value == "physical" || value == "core" || value == "cores") {
    out = PinPolicy::Physical;
    return true;
  }
  if (value == "compact" || value == "logical") {
    out = PinPolicy::Compact;
    return true;
  }
  return false;
}

std::vector<int> allowed_cpus() {
  cpu_set_t set;
  CPU_ZERO(&set);
  std::vector<int> cpus;
  if (::sched_getaffinity(0, sizeof(set), &set) != 0) return cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &set)) cpus.push_back(cpu);
  }
  return cpus;
}

PinPlan plan_pinning(PinPolicy policy, int workers) {
  PinPlan plan;
  const int count = std::max(1, workers);
  const std::vector<int> allowed = allowed_cpus();

  if (policy == PinPolicy::None || allowed.empty()) {
    plan.source = "none";
    return plan;
  }

  if (policy == PinPolicy::Compact) {
    plan.source = "compact-order";
    for (int i = 0; i < count; ++i) plan.cpus.push_back(allowed[static_cast<std::size_t>(
        i % static_cast<int>(allowed.size()))]);
    return plan;
  }

  // physical: group allowed CPUs by their SMT sibling set, then take one CPU per core
  // before taking the second sibling of any core.
  std::map<int, std::vector<int>> cores;  // min CPU of the sibling set -> siblings
  for (const int cpu : allowed) {
    const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                             "/topology/thread_siblings_list";
    const std::string text = read_small_file(path);
    std::vector<int> siblings = text.empty() ? std::vector<int>{cpu} : expand_cpu_list(text);
    if (siblings.empty()) siblings.push_back(cpu);
    // Keep only CPUs this process may actually use.
    std::vector<int> usable;
    for (const int sibling : siblings) {
      if (std::find(allowed.begin(), allowed.end(), sibling) != allowed.end()) {
        usable.push_back(sibling);
      }
    }
    if (usable.empty()) usable.push_back(cpu);
    cores.emplace(*std::min_element(usable.begin(), usable.end()), std::move(usable));
  }

  if (cores.empty()) {
    plan.source = "compact-order";
    for (int i = 0; i < count; ++i) {
      plan.cpus.push_back(allowed[static_cast<std::size_t>(i % static_cast<int>(allowed.size()))]);
    }
    return plan;
  }

  plan.source = "thread_siblings_list";
  std::size_t widest = 0;
  for (const auto& [first, siblings] : cores) {
    (void)first;
    widest = std::max(widest, siblings.size());
  }
  for (std::size_t level = 0; level < widest && static_cast<int>(plan.cpus.size()) < count;
       ++level) {
    for (const auto& [first, siblings] : cores) {
      (void)first;
      if (level < siblings.size() && static_cast<int>(plan.cpus.size()) < count) {
        plan.cpus.push_back(siblings[level]);
      }
    }
  }
  // More workers than usable CPUs: wrap (two workers on one CPU is a real setup, it
  // just is not "pinned to distinct cores" any more).
  for (std::size_t i = 0; static_cast<int>(plan.cpus.size()) < count; ++i) {
    plan.cpus.push_back(plan.cpus[i % plan.cpus.size()]);
  }
  return plan;
}

void pin_current_thread(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  const int rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set);
  if (rc != 0) {
    throw Error(ErrorCode::Runtime, "pthread_setaffinity_np(cpu=" + std::to_string(cpu) +
                                        ") failed: " + std::strerror(rc) +
                                        " (is the CPU outside the allowed set?)");
  }
}

int current_cpu() {
  const int cpu = ::sched_getcpu();
  return cpu >= 0 ? cpu : -1;
}

}  // namespace umb
