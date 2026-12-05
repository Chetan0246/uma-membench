#include "umembench/stats.h"

#include <algorithm>
#include <cmath>

namespace umb {

double percentile_sorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted.front();
  p = std::clamp(p, 0.0, 1.0);
  const double idx = p * static_cast<double>(sorted.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(idx));
  const auto hi = static_cast<std::size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

Summary summarize(std::vector<double> samples) {
  Summary s;
  s.n = samples.size();
  if (samples.empty()) return s;

  std::sort(samples.begin(), samples.end());
  s.min = samples.front();
  s.max = samples.back();
  s.median = percentile_sorted(samples, 0.5);
  s.p05 = percentile_sorted(samples, 0.05);
  s.p95 = percentile_sorted(samples, 0.95);
  s.p99 = percentile_sorted(samples, 0.99);

  double sum = 0.0;
  for (double v : samples) sum += v;
  s.mean = sum / static_cast<double>(samples.size());

  if (samples.size() >= 2) {
    double sq = 0.0;
    for (double v : samples) {
      const double d = v - s.mean;
      sq += d * d;
    }
    s.stdev = std::sqrt(sq / static_cast<double>(samples.size() - 1));
  }
  s.cv = (s.mean != 0.0) ? s.stdev / s.mean : 0.0;

  const double q1 = percentile_sorted(samples, 0.25);
  const double q3 = percentile_sorted(samples, 0.75);
  const double iqr = q3 - q1;
  const double lo = q1 - 1.5 * iqr;
  const double hi = q3 + 1.5 * iqr;
  for (double v : samples) {
    if (v < lo || v > hi) ++s.outliers;
  }
  return s;
}

}  // namespace umb
