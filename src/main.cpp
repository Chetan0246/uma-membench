// Entry point: argument handling lives in cli.cpp (unit-testable), so main() only
// translates exceptions into exit codes.

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "umembench/cli.h"
#include "umembench/error.h"

int main(int argc, char** argv) {
  try {
    const std::vector<std::string> args(argv + 1, argv + argc);
    return umb::dispatch_cli(umb::parse_cli(args));
  } catch (const umb::Error& e) {
    std::fprintf(stderr, "uma-bench: error: %s\n", e.what());
    return umb::exit_code_of(e.code());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "uma-bench: unexpected error: %s\n", e.what());
    return umb::exit_code_of(umb::ErrorCode::Runtime);
  }
}
