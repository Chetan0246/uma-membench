// Internal helpers shared between the single-run driver (runner.cpp) and the
// concurrency driver (contention.cpp). Not installed, not part of the public API.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "umembench/config.h"
#include "umembench/hardware.h"
#include "umembench/serialize.h"
#include "umembench/thermal.h"

namespace umb::internal {

/// Enforces the per-run memory policy: policy cap plus a safety margin against
/// MemAvailable. `extra_required_bytes` lets the concurrency driver account for a
/// second stream running at the same time.
void check_memory_policy(const Config& cfg, const HardwareSnapshot& hw,
                         std::uint64_t extra_required_bytes = 0);

std::string sanitize(std::string_view s);

std::string make_experiment_id(const Config& cfg, const HardwareSnapshot& hw);

int stoi_or(const std::string& text, int fallback);

/// One complete single-stream run (baseline). Returns 0 and fills `out` on success.
/// `contention` (optional) is copied into the outcome before serialization, and makes
/// the run sample thermal state around the measured window. `forced_experiment_id`
/// lets the concurrency driver name baselines instead of timestamping them.
int run_one(Config& cfg, RunOutcome* out, const ContentionInfo* contention = nullptr,
            const std::string* forced_experiment_id = nullptr,
            std::function<void()>* measured_gate = nullptr);

void print_summary(const Config& cfg, const RunOutcome& outcome, const std::string& dir);

}  // namespace umb::internal
