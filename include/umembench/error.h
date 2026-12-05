#pragma once

#include <stdexcept>
#include <string>

namespace umb {

/// Exit codes are part of the CLI contract and are mirrored in README.md.
enum class ErrorCode {
  Usage = 1,               // bad command line
  Config = 2,              // bad config value / unusable output directory
  BackendUnavailable = 3,  // requested backend not runnable on this machine
  Runtime = 4,             // allocation, I/O, GPU/API failure during setup or run
  Verification = 5,        // results failed a correctness check
};

/// Policy: exceptions are used for setup/teardown failures only. No code inside a
/// timed region throws, so timing numbers are never contaminated by unwinding.
class Error : public std::runtime_error {
 public:
  Error(ErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}
  ErrorCode code() const noexcept { return code_; }

 private:
  ErrorCode code_;
};

inline int exit_code_of(ErrorCode c) { return static_cast<int>(c); }

}  // namespace umb
