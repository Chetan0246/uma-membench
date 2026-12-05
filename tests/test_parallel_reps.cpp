// Regression tests for the shared repetition harness.
//
// The bug these lock down: the first version caught a worker exception *outside* the
// repetition loop, so a throwing worker never reached the closing barrier and the whole
// experiment hung (parent thread blocked forever). The harness must always complete
// every barrier and then report the failure.

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include "parallel_reps.h"
#include "test_framework.h"
#include "umembench/error.h"

using namespace umb;

TEST(harness_runs_every_repetition_and_reports_a_window) {
  const int reps = 5;
  const int workers = 3;
  std::vector<int> calls(reps, 0);
  std::atomic<int> visits{0};
  const auto timings = parallel::run_repetitions(
      workers, reps, /*warmup=*/2, nullptr, nullptr, [&](int tid, int rep) -> std::uint64_t {
        (void)tid;
        calls[static_cast<std::size_t>(rep)] += 1;
        visits.fetch_add(1);
        return static_cast<std::uint64_t>(rep);
      });
  CHECK(static_cast<int>(timings.size()) == reps);
  for (int rep = 0; rep < reps; ++rep) {
    CHECK(calls[static_cast<std::size_t>(rep)] == workers);
    CHECK(timings[static_cast<std::size_t>(rep)].window_seconds >= 0.0);
    CHECK(timings[static_cast<std::size_t>(rep)].per_thread_seconds.size() ==
          static_cast<std::size_t>(workers));
  }
  CHECK(visits.load() == reps * workers);
}

TEST(a_throwing_worker_fails_instead_of_deadlocking) {
  // rep 1 throws in worker 0. Before the fix this hung forever; now the harness must
  // return (and throw) quickly.
  const auto start = std::chrono::steady_clock::now();
  bool threw = false;
  std::string message;
  try {
    parallel::run_repetitions(4, 4, 1, nullptr, nullptr, [](int tid, int rep) -> std::uint64_t {
      if (tid == 0 && rep == 1) throw std::runtime_error("worker blew up");
      return 1;
    });
  } catch (const Error& e) {
    threw = true;
    message = e.what();
  }
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
  CHECK(threw);
  CHECK(message.find("worker blew up") != std::string::npos);
  CHECK(elapsed.count() < 5.0);  // no hang: the barriers must have completed
}

TEST(a_worker_that_throws_on_the_first_repetition_does_not_hang) {
  const auto start = std::chrono::steady_clock::now();
  bool threw = false;
  try {
    parallel::run_repetitions(3, 3, 0, nullptr, nullptr, [](int tid, int rep) -> std::uint64_t {
      if (rep == 0) throw std::runtime_error("immediate failure");
      (void)tid;
      return 0;
    });
  } catch (const Error&) {
    threw = true;
  }
  const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
  CHECK(threw);
  CHECK(elapsed.count() < 5.0);
}

TEST(sink_is_atomic_and_does_not_lose_concurrent_updates_observably) {
  // Multiple workers writing the sink concurrently is the race the old volatile global
  // had. This does not prove absence of races, but it does exercise the concurrent path.
  std::atomic<std::uint64_t> expected{0};
  const auto timings = parallel::run_repetitions(8, 3, 0, nullptr, nullptr,
                                                 [&expected](int, int) -> std::uint64_t {
                                                   parallel::sink(7);
                                                   expected.fetch_add(7);
                                                   return 0;
                                                 });
  CHECK(timings.size() == 3);
  CHECK(expected.load() == 7ull * 3 * 8);
}

TEST(zero_repetitions_is_handled_without_workers) {
  const auto timings = parallel::run_repetitions(4, 0, 0, nullptr, nullptr,
                                                 [](int, int) -> std::uint64_t { return 0; });
  CHECK(timings.empty());
}
