#include <cmath>
#include <vector>

#include "test_framework.h"
#include "umembench/stats.h"

using namespace umb;

TEST(percentile_interpolates_linearly) {
  const std::vector<double> v{1, 2, 3, 4, 5};
  CHECK_NEAR(percentile_sorted(v, 0.0), 1.0, 1e-12);
  CHECK_NEAR(percentile_sorted(v, 0.5), 3.0, 1e-12);
  CHECK_NEAR(percentile_sorted(v, 0.25), 2.0, 1e-12);
  CHECK_NEAR(percentile_sorted(v, 1.0), 5.0, 1e-12);
  CHECK_NEAR(percentile_sorted(std::vector<double>{1, 2, 3, 4}, 0.5), 2.5, 1e-12);
}

TEST(summary_of_known_sample) {
  const Summary s = summarize({1, 2, 3, 4, 5});
  CHECK(s.n == 5);
  CHECK_NEAR(s.mean, 3.0, 1e-12);
  CHECK_NEAR(s.median, 3.0, 1e-12);
  CHECK_NEAR(s.min, 1.0, 1e-12);
  CHECK_NEAR(s.max, 5.0, 1e-12);
  CHECK_NEAR(s.stdev, std::sqrt(2.5), 1e-12);  // sample stdev (n-1)
  CHECK_NEAR(s.cv, std::sqrt(2.5) / 3.0, 1e-12);
  CHECK(s.outliers == 0);
}

TEST(summary_degrades_safely) {
  const Summary empty = summarize({});
  CHECK(empty.n == 0);
  CHECK_NEAR(empty.mean, 0.0, 1e-12);

  const Summary one = summarize({7.0});
  CHECK(one.n == 1);
  CHECK_NEAR(one.mean, 7.0, 1e-12);
  CHECK_NEAR(one.stdev, 0.0, 1e-12);  // undefined with n=1, reported as 0
  CHECK_NEAR(one.cv, 0.0, 1e-12);

  const Summary constant = summarize({5, 5, 5});
  CHECK_NEAR(constant.stdev, 0.0, 1e-12);
  CHECK_NEAR(constant.cv, 0.0, 1e-12);
}

TEST(outliers_use_the_iqr_rule) {
  // A tight cluster plus one far value: exactly one outlier.
  const Summary s = summarize({10, 10, 10, 10, 10, 1000});
  CHECK(s.outliers == 1);
}
