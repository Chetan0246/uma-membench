#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace umb {

/// Where worker threads are allowed to run.
///
/// `None` keeps the previous behaviour (OS scheduling), so existing results stay
/// comparable; `Physical` and `Compact` pin, which removes migration between cores and
/// between SMT siblings. Pinning changes what is measured (cache/SMT locality), so the
/// policy and the actual CPUs are always recorded.
enum class PinPolicy { None, Physical, Compact };

std::string_view to_string(PinPolicy policy);
bool parse_pin_policy(std::string_view text, PinPolicy& out);

/// Logical CPUs this process may use (sched_getaffinity), ascending.
std::vector<int> allowed_cpus();

/// One CPU per worker, in worker order.
///
/// `Physical`: one thread per physical core first, then the SMT siblings of those cores
/// (topology from /sys/devices/system/cpu/cpuN/topology/thread_siblings_list). Falls back
/// to compact order when the topology cannot be read — and says so in `source`.
/// `Compact`: worker i -> i-th allowed logical CPU.
struct PinPlan {
  std::vector<int> cpus;
  std::string source;  // "thread_siblings_list" | "compact-order" | "none"
};
PinPlan plan_pinning(PinPolicy policy, int workers);

/// Pins the calling thread to `cpu`. Throws umb::Error{Runtime} when the kernel refuses.
void pin_current_thread(int cpu);

/// Logical CPU the calling thread is on right now, or -1 when unreadable.
int current_cpu();

/// Recorded form of a pinning decision (metadata.cpu_pin).
struct PinReport {
  std::string policy = "none";
  std::string source = "none";
  std::vector<int> requested;
  std::vector<int> observed;  // sched_getcpu() inside each worker after pinning
};

}  // namespace umb
