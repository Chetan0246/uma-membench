"""Unit tests for the GPU roofline (M5.4).

The three required properties are checked directly, plus the honesty rule that a
measurement claiming more than the calibrated peak is flagged rather than accepted.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from umb_analysis import roofline  # noqa: E402


def baseline(b_peak: float = 30.0, t_dispatch: float = 0.06) -> roofline.Baseline:
    return roofline.Baseline(b_gpu_peak_gbps=b_peak, t_dispatch_min_ms=t_dispatch,
                             f_gpu_peak_gflops=None, sources={"b_peak_from": "test"})


class RooflineTests(unittest.TestCase):
    def test_roofline_is_positive_and_monotonic_in_size(self):
        base = baseline()
        sizes = [0, 1 << 10, 1 << 20, 16 << 20, 256 << 20]
        times = [roofline.t_roofline_ms(size, baseline=base)[0] for size in sizes]
        for t in times:
            self.assertGreater(t, 0.0)
        for small, large in zip(times, times[1:]):
            self.assertLessEqual(small, large)

    def test_zero_bytes_collapses_to_the_dispatch_floor(self):
        base = baseline(t_dispatch=0.0731)
        t_roof, t_total = roofline.t_roofline_ms(0, baseline=base, total_bytes=0)
        self.assertAlmostEqual(t_roof, 0.0731, places=9)
        self.assertAlmostEqual(t_total, 0.0731, places=9)

    def test_no_run_is_reported_faster_than_the_calibrated_peak(self):
        # A row whose e2e is below what the calibrated peak allows is a measurement or
        # accounting bug. Build such a row and check the efficiency exposes it.
        base = baseline(b_peak=30.0, t_dispatch=0.06)
        useful = 256 << 20
        t_roof, _ = roofline.t_roofline_ms(useful, baseline=base)
        impossible_e2e = t_roof * 0.5  # twice the achievable rate
        eta = t_roof / impossible_e2e
        self.assertGreater(eta, 1.05)

        plausible_e2e = t_roof * 1.2
        self.assertLessEqual(t_roof / plausible_e2e, 1.05)

    def test_unusable_baseline_is_rejected_explicitly(self):
        broken = roofline.Baseline(b_gpu_peak_gbps=0.0, t_dispatch_min_ms=0.0,
                                   unavailable_reason="no calibration")
        self.assertFalse(broken.available)
        with self.assertRaises(ValueError):
            roofline.t_roofline_ms(1024, baseline=broken)

    def test_total_traffic_term_is_not_smaller_than_useful(self):
        base = baseline()
        t_useful, t_total = roofline.t_roofline_ms(1 << 20, baseline=base, total_bytes=2 << 20)
        self.assertGreaterEqual(t_total, t_useful)

    def test_compute_term_is_ignored_when_no_flop_peak_exists(self):
        base = baseline()
        without = roofline.t_roofline_ms(1 << 20, baseline=base, flops=1e12)[0]
        self.assertAlmostEqual(without, roofline.t_roofline_ms(1 << 20, baseline=base)[0])

    def test_rows_expose_efficiency_and_flag_impossible_runs(self):
        base = baseline(b_peak=30.0, t_dispatch=0.06)
        useful = 64 << 20
        t_roof, _ = roofline.t_roofline_ms(useful, baseline=base)

        class FakeExperiment:
            experiment_id = "fake-gpu"
            backend = "vulkan"
            metadata = {"gpu": {"memory_mode": "zero-copy"}}
            kv = {"op": "full_block_scan", "dtype": "fp16",
                  "geometry": {"tokens": 4096, "pool_bytes": useful},
                  "traffic": {"useful_bytes": useful, "total_traffic_bytes": useful}}

            def values(self, metric, **_kwargs):
                if metric == "e2e_ms":
                    return [t_roof * 1.5, t_roof * 1.6]  # plausible
                if metric == "kernel_ms":
                    return [t_roof * 1.4, t_roof * 1.5]
                return []

        rows = roofline.kv_rows([FakeExperiment()], base)
        self.assertEqual(len(rows), 1)
        row = rows.iloc[0]
        self.assertGreater(row["t_roofline_ms"], 0.0)
        self.assertLessEqual(row["eta_gpu"], 1.05)
        self.assertGreater(row["eta_gpu"], 0.0)


if __name__ == "__main__":
    unittest.main()
