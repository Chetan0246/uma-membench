// Repetition harness shared by the CPU memory backend and the KV module.
//
// Why it is shared and why it looks like this:
//
//  * `std::barrier` aligns every repetition, so a worker's own window and the parent's
//    wall-clock window cover the same interval.
//  * A worker exception must NOT leave the other workers parked on a barrier. The
//    earlier version caught outside the loop, so one throwing worker hung the whole
//    experiment (the parent blocked on its arrival forever). The catch is now *inside*
//    the loop: a failed worker still arrives at both barriers for the remaining
//    repetitions, does no work, and the failure is rethrown after the join.
//  * `sink()` uses an atomic rather than a volatile global: `volatile` does not make a
//    read-modify-write atomic, so concurrent sink stores were a data race (undefined
//    behaviour), even though the lost updates were harmless for the measurement.

#pragma once

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "umembench/affinity.h"
#include "umembench/error.h"
#include "umembench/timing.h"

namespace umb::parallel {

/// Keeps a value the optimiser cannot remove. Relaxed ordering is enough: the value
/// is a sink, never a synchronisation signal.
inline void sink(std::uint64_t value) {
  static std::atomic<std::uint64_t> accumulator{0};
  accumulator.fetch_add(value, std::memory_order_relaxed);
}

struct RepTiming {
  std::vector<double> per_thread_seconds;
  std::vector<std::uint64_t> per_thread_acc;
  double window_seconds = 0.0;
};

/// Runs `total_reps` timed repetitions of `body(thread_index, repetition_index)`
/// across `threads` workers. The calling thread takes part in the barriers without
/// doing work, so it measures exactly the window the workers run in.
///
/// `gate_warmup` fires before the first repetition, `gate_measured` before the first
/// measured one (both optional, used only by the concurrency driver).
template <typename Body>
std::vector<RepTiming> run_repetitions(int threads, int total_reps, int warmup_reps,
                                      std::function<void()>* gate_warmup,
                                      std::function<void()>* gate_measured, Body&& body,
                                      const std::vector<int>* pin_cpus = nullptr,
                                      std::vector<int>* observed_cpus = nullptr) {
  const int workers = std::max(1, threads);
  std::vector<RepTiming> timings(static_cast<std::size_t>(std::max(0, total_reps)));
  for (auto& timing : timings) {
    timing.per_thread_seconds.assign(static_cast<std::size_t>(workers), 0.0);
    timing.per_thread_acc.assign(static_cast<std::size_t>(workers), 0);
  }
  if (total_reps <= 0) return timings;

  std::barrier<> sync(workers + 1);
  std::atomic<int> failures{0};
  std::mutex failure_mutex;
  std::string failure_message;
  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(workers));

  for (int tid = 0; tid < workers; ++tid) {
    pool.emplace_back([&, tid] {
      // Pin before the first barrier, so warm-up, allocation/first touch and every
      // measured pass run on the assigned CPU.
      if (pin_cpus != nullptr && tid < static_cast<int>(pin_cpus->size())) {
        pin_current_thread((*pin_cpus)[static_cast<std::size_t>(tid)]);
        if (observed_cpus != nullptr && static_cast<std::size_t>(tid) < observed_cpus->size()) {
          (*observed_cpus)[static_cast<std::size_t>(tid)] = current_cpu();
        }
      }
      bool failed = false;
      for (int rep = 0; rep < total_reps; ++rep) {
        sync.arrive_and_wait();
        const auto t0 = SteadyClock::now();
        std::uint64_t acc = 0;
        if (!failed) {
          try {
            acc = body(tid, rep);
          } catch (const std::exception& e) {
            // Record and keep arriving at the barriers: stopping here would deadlock
            // every other worker and the parent thread.
            {
              const std::lock_guard<std::mutex> lock(failure_mutex);
              failure_message = e.what();
            }
            failures.fetch_add(1);
            failed = true;
          } catch (...) {
            {
              const std::lock_guard<std::mutex> lock(failure_mutex);
              failure_message = "non-standard exception in worker thread";
            }
            failures.fetch_add(1);
            failed = true;
          }
        }
        const auto t1 = SteadyClock::now();
        RepTiming& timing = timings[static_cast<std::size_t>(rep)];
        timing.per_thread_seconds[static_cast<std::size_t>(tid)] = seconds_between(t0, t1);
        timing.per_thread_acc[static_cast<std::size_t>(tid)] = acc;
        sync.arrive_and_wait();
      }
    });
  }

  for (int rep = 0; rep < total_reps; ++rep) {
    if (gate_warmup != nullptr && rep == 0) (*gate_warmup)();
    if (gate_measured != nullptr && rep == warmup_reps) (*gate_measured)();
    sync.arrive_and_wait();
    const auto t0 = SteadyClock::now();
    sync.arrive_and_wait();
    const auto t1 = SteadyClock::now();
    timings[static_cast<std::size_t>(rep)].window_seconds = seconds_between(t0, t1);
  }
  for (auto& worker : pool) worker.join();
  if (failures.load() != 0) {
    throw Error(ErrorCode::Runtime, "worker thread failed: " + failure_message);
  }
  return timings;
}

}  // namespace umb::parallel
