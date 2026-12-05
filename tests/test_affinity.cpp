// Thread-affinity tests (M4.3).
//
// Pinning changes what is measured, so the policy and the CPUs that were actually used are
// recorded. These tests cover parsing, planning (compact and physical) and the kernel
// round-trip of the affinity call itself.

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "test_framework.h"
#include "umembench/affinity.h"
#include "umembench/error.h"
#include "umembench/hardware.h"

using namespace umb;
namespace fs = std::filesystem;

namespace {

std::string siblings_of(int cpu) {
  return read_small_file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                         "/topology/thread_siblings_list");
}

}  // namespace

TEST(pin_policy_vocabulary) {
  PinPolicy policy{};
  CHECK(parse_pin_policy("none", policy) && policy == PinPolicy::None);
  CHECK(parse_pin_policy("Physical", policy) && policy == PinPolicy::Physical);
  CHECK(parse_pin_policy(" compact ", policy) && policy == PinPolicy::Compact);
  CHECK(!parse_pin_policy("random", policy));
  CHECK(to_string(PinPolicy::Physical) == "physical");
}

TEST(compact_plan_uses_the_first_allowed_cpus_in_order) {
  const std::vector<int> allowed = allowed_cpus();
  CHECK(!allowed.empty());
  const PinPlan plan = plan_pinning(PinPolicy::Compact, 3);
  CHECK(plan.source == "compact-order");
  CHECK(plan.cpus.size() == 3);
  for (std::size_t i = 0; i < plan.cpus.size() && i < allowed.size(); ++i) {
    CHECK(plan.cpus[i] == allowed[i]);
  }
  // Every planned CPU must be one this process may use.
  for (const int cpu : plan.cpus) {
    CHECK(std::find(allowed.begin(), allowed.end(), cpu) != allowed.end());
  }
}

TEST(none_plan_pins_nothing) {
  const PinPlan plan = plan_pinning(PinPolicy::None, 4);
  CHECK(plan.cpus.empty());
  CHECK(plan.source == "none");
}

TEST(physical_plan_gives_distinct_cores_when_they_exist) {
  const PinPlan plan = plan_pinning(PinPolicy::Physical, 2);
  CHECK(plan.cpus.size() == 2);
  if (plan.source != "thread_siblings_list") {
    // No topology in this environment: the plan must say so rather than pretend.
    CHECK(plan.source == "compact-order");
    return;
  }
  const std::string a = siblings_of(plan.cpus[0]);
  const std::string b = siblings_of(plan.cpus[1]);
  CHECK(!a.empty());
  CHECK(!b.empty());
  CHECK(a != b);  // two workers on two different physical cores
}

TEST(pinning_a_thread_is_observable_and_reversible) {
  const std::vector<int> allowed = allowed_cpus();
  if (allowed.empty()) return;
  const int target = allowed.front();
  try {
    pin_current_thread(target);
  } catch (const Error&) {
    std::printf("  skipped: kernel refused pthread_setaffinity_np in this environment\n");
    return;
  }
  CHECK(current_cpu() == target);

  // Restore the full allowed set so later tests are not constrained.
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const int cpu : allowed) CPU_SET(cpu, &set);
  CHECK(pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0);
}

TEST(pinning_an_illegal_cpu_fails_loudly) {
  // CPU_SET() cannot represent an absurd id portably, so use one beyond CPU_SETSIZE.
  bool threw = false;
  try {
    pin_current_thread(99999);
  } catch (const Error& e) {
    threw = e.code() == ErrorCode::Runtime;
  }
  CHECK(threw);
}
