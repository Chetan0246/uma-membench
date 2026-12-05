#pragma once

#include <chrono>
#include <string>

namespace umb {

/// Monotonic clock. Deliberately the only timing source in the skeleton:
/// cycle counters (rdtsc / rdpmc) need per-machine calibration and perf_event
/// is restricted here (perf_event_paranoid=2) — see docs/roadmap.md.
using SteadyClock = std::chrono::steady_clock;

inline double seconds_between(SteadyClock::time_point a, SteadyClock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

/// UTC ISO-8601 with microseconds, e.g. "2026-05-01T10:00:00.123456Z".
std::string now_utc_iso8601();

class ScopedTimer {
 public:
  ScopedTimer() : start_(SteadyClock::now()) {}
  void reset() { start_ = SteadyClock::now(); }
  double elapsed_s() const { return seconds_between(start_, SteadyClock::now()); }

 private:
  SteadyClock::time_point start_;
};

}  // namespace umb
