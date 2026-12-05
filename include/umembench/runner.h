#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "umembench/config.h"

namespace umb {

/// Full experiment lifecycle. Throws umb::Error on failure; otherwise returns 0.
int run_experiment(Config cfg);

/// Runs one experiment per working-set size, then writes `<out>/sweep-summary.csv`
/// and prints a sweep table. `skip_over_budget` turns a size above the memory
/// budget into a warning instead of an error (used by presets, never by an
/// explicit user-supplied list).
int run_sweep(Config base, const std::vector<std::uint64_t>& sizes, bool skip_over_budget);

/// Sizes derived from the *discovered* cache hierarchy (never hard-coded), rounded
/// down to a multiple of `stride` and clipped to `max_size`.
std::vector<std::uint64_t> sweep_preset_sizes(std::string_view preset, std::uint64_t stride,
                                              std::uint64_t max_size);

/// Human-readable description of every backend's runtime status, for --list-backends.
std::string describe_backends();

/// Hardware snapshot as text, for --print-hardware.
std::string describe_hardware();

}  // namespace umb
