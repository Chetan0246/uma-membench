// Headless test harness: no gtest, no external dependency.
// The registry lives in an inline function-local static, so the header can be
// included from any number of translation units without an extra library.
#pragma once

#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace umbtest {

struct Case {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}
inline int& failure_count() {
  static int n = 0;
  return n;
}
inline std::string& current_test() {
  static std::string name;
  return name;
}

struct Registrar {
  Registrar(std::string name, std::function<void()> fn) {
    registry().push_back(Case{std::move(name), std::move(fn)});
  }
};

inline void report(const char* kind, const char* file, int line, const std::string& detail) {
  std::fprintf(stderr, "  %s %s:%d [%s] %s\n", kind, file, line, current_test().c_str(),
               detail.c_str());
}

inline void check(bool condition, const char* expr, const char* file, int line) {
  if (!condition) {
    ++failure_count();
    report("FAIL", file, line, std::string("expected: ") + expr);
  }
}

inline void check_near(double a, double b, double tol, const char* expr, const char* file,
                       int line) {
  const double diff = a - b;
  if (diff > tol || diff < -tol) {
    ++failure_count();
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s (%.17g vs %.17g, tol %g)", expr, a, b, tol);
    report("FAIL", file, line, buf);
  }
}

inline int run_all() {
  int failed = 0;
  for (auto& c : registry()) {
    current_test() = c.name;
    const int before = failure_count();
    try {
      c.fn();
    } catch (const std::exception& e) {
      ++failure_count();
      report("FAIL", __FILE__, __LINE__, std::string("unexpected exception: ") + e.what());
    } catch (...) {
      ++failure_count();
      report("FAIL", __FILE__, __LINE__, "unexpected non-std exception");
    }
    const bool ok = (failure_count() == before);
    std::printf("[%s] %s\n", ok ? "ok  " : "FAIL", c.name.c_str());
    if (!ok) ++failed;
  }
  std::printf("\n%zu test(s) run, %d failed\n", registry().size(), failed);
  return failed == 0 ? 0 : 1;
}

}  // namespace umbtest

#define TEST(name)                                        \
  static void name();                                     \
  static ::umbtest::Registrar umb_reg_##name(#name, name); \
  static void name()

#define CHECK(cond) ::umbtest::check((cond), #cond, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) \
  ::umbtest::check_near((a), (b), (tol), #a " ~= " #b, __FILE__, __LINE__)

/// Expect an umb::Error with the given code from `expr`.
#define CHECK_THROWS_CODE(expr, expected_code)                                     \
  do {                                                                             \
    bool caught = false;                                                           \
    try {                                                                          \
      (void)(expr);                                                                \
    } catch (const ::umb::Error& e) {                                              \
      caught = true;                                                               \
      CHECK(::umb::exit_code_of(e.code()) == ::umb::exit_code_of(expected_code));   \
    }                                                                              \
    CHECK(caught);                                                                 \
  } while (false)
