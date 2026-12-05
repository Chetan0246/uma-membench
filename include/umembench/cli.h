#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "umembench/config.h"
#include "umembench/contention.h"
#include "umembench/kv.h"

namespace umb {

/// Result of command-line parsing: a fully resolved, validated Config plus any
/// mode that is not a single run (sweep / informational).
struct CliOptions {
  Config config;
  bool dry_run = false;
  bool want_help = false;
  bool want_version = false;
  bool want_list_backends = false;
  bool want_print_hardware = false;

  bool sweep = false;
  bool sweep_skip_over_budget = false;  // presets skip; explicit lists must fit
  std::string sweep_preset;             // e.g. "caches"
  std::vector<std::uint64_t> sweep_sizes;

  bool contention_mode = false;
  ContentionPlan contention;

  bool kv_mode = false;
  kv::Spec kv_spec;
  std::string kv_out_dir = "results";
  bool kv_force = false;

  // KV sweeps (M4.4)
  Backend kv_backend = Backend::Cpu;
  bool kv_sweep = false;
  std::vector<std::uint64_t> kv_sweep_tokens;
  std::vector<double> kv_sweep_selectivity;
  double kv_selectivity = 0.0;
  bool kv_selectivity_given = false;
};

/// Parses arguments (without argv[0]): subcommands `cpu`, `gpu`, `run` and the
/// legacy flat `--key value` form are both accepted. Resolves the config file,
/// CLI overrides and validation, so callers get a Config they can trust.
/// Throws umb::Error{Usage} for malformed command lines.
CliOptions parse_cli(const std::vector<std::string>& args);

/// Runs whatever the options ask for. Returns the process exit code.
int dispatch_cli(const CliOptions& options);

std::string usage_text();

/// Resolved-config dump used by --dry-run (also handy in tests and issues).
std::string describe_config(const Config& cfg);

}  // namespace umb
