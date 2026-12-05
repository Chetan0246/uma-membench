#pragma once

#include <cstddef>
#include <vector>

namespace umb {

struct Summary {
  std::size_t n = 0;
  double mean = 0.0;
  double median = 0.0;
  double stdev = 0.0;  // sample standard deviation (n-1); 0 when n < 2
  double min = 0.0;
  double max = 0.0;
  double p05 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double cv = 0.0;              // stdev / mean (coefficient of variation)
  std::size_t outliers = 0;     // outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
};

/// Linear-interpolated percentile over an already-sorted vector. p in [0, 1].
double percentile_sorted(const std::vector<double>& sorted, double p);

/// Takes the samples by value because it sorts them.
Summary summarize(std::vector<double> samples);

}  // namespace umb
