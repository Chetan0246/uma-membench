"""Statistics for experiment analysis.

Deliberately dependency-free (no numpy/scipy) and deliberately the *same*
definitions as the C++ engine (src/stats.cpp) so that `python -m uma_membench
verify` can cross-check one implementation against the other.

Definitions:
  median / percentiles : linear interpolation on the sorted sample
  stdev                : sample standard deviation (n - 1 divisor)
  cv                   : stdev / mean, 0 when mean == 0
  outliers             : outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence."""
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    p = min(max(p, 0.0), 1.0)
    index = p * (len(values) - 1)
    lo = math.floor(index)
    hi = math.ceil(index)
    frac = index - lo
    return float(values[lo]) * (1.0 - frac) + float(values[hi]) * frac


def median(values: Sequence[float]) -> float:
    return percentile(sorted(values), 0.5)


def stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(math.fsum((v - m) ** 2 for v in values) / (len(values) - 1))


def summarize(values: Sequence[float]) -> dict:
    """Same field names as the `summary` array in metadata.json."""
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0,
                "p05": 0.0, "p95": 0.0, "p99": 0.0, "cv": 0.0, "outliers": 0}
    ordered = sorted(float(v) for v in values)
    m = mean(ordered)
    sd = stdev(ordered)
    q1 = percentile(ordered, 0.25)
    q3 = percentile(ordered, 0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "n": len(ordered),
        "mean": m,
        "median": percentile(ordered, 0.5),
        "stdev": sd,
        "min": ordered[0],
        "max": ordered[-1],
        "p05": percentile(ordered, 0.05),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
        "cv": (sd / m) if m else 0.0,
        "outliers": sum(1 for v in ordered if v < lo or v > hi),
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    iterations: int = 2000,
    confidence: float = 0.95,
    seed: int = 12345,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean.

    A seed is mandatory-by-default: the same data must produce the same interval
    on every machine, otherwise the error bars are not reproducible.
    """
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))
    rng = random.Random(seed)
    n = len(values)
    estimates = [
        math.fsum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iterations)
    ]
    estimates.sort()
    tail = (1.0 - confidence) / 2.0
    return (percentile(estimates, tail), percentile(estimates, 1.0 - tail))


def relative_difference(baseline: float, candidate: float) -> float:
    """(candidate - baseline) / baseline, guarding against a zero baseline."""
    if baseline == 0:
        return float("nan") if candidate else 0.0
    return (candidate - baseline) / baseline


def welch_ratio_ci(a: Sequence[float], b: Sequence[float], *, seed: int = 12345) -> tuple[float, float]:
    """Bootstrap CI of mean(b) / mean(a). Handy for "GPU vs CPU" style claims.

    Returns (nan, nan) when either sample is empty or the denominator mean is 0.
    """
    if not a or not b:
        return (float("nan"), float("nan"))
    ma, mb = mean(a), mean(b)
    if ma == 0:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    ratios = []
    for _ in range(2000):
        sa = [a[rng.randrange(len(a))] for _ in range(len(a))]
        sb = [b[rng.randrange(len(b))] for _ in range(len(b))]
        m = mean(sa)
        if m:
            ratios.append(mean(sb) / m)
    if not ratios:
        return (float("nan"), float("nan"))
    ratios.sort()
    return (percentile(ratios, 0.025), percentile(ratios, 0.975))
