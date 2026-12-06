"""Unit tests for the parameterized Modeled NMC engine (M7).

The three required properties are checked directly:

1. **Boundary collapse** — at ``m_bw = 1, alpha_o = 1, T_launch = T_dispatch_min,
   B_host_peak = B_gpu_peak, F_nmc = F_gpu_peak`` the model must equal the M5 roofline
   (``T_roofline_total_ms``) to within 1e-9.
2. **Monotonicity** — time strictly decreases with ``m_bw``, strictly increases with
   ``T_launch`` and with the bytes moved.
3. **Strict labelling** — every model-derived column of every emitted table carries the
   "Modeled NMC" label, so a modelled number cannot be read as a measurement.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from umb_analysis import nmc_model as nmc  # noqa: E402
from umb_analysis import roofline  # noqa: E402

#: Columns that identify a row (measured or assumed inputs) rather than being modelled.
IDENTITY_COLUMNS = {
    "op",
    "tokens",
    "selectivity",
    "pool_bytes",
    "reference",
    "reference fit R^2",
    "reference points",
    "measured best-host time (ms)",
    "measured cpu time (ms)",
    "measured gpu zero-copy time (ms)",
}


def baseline(b_peak: float = 40.5, t_dispatch: float = 0.0605,
             f_peak: float | None = None) -> roofline.Baseline:
    return roofline.Baseline(b_gpu_peak_gbps=b_peak, t_dispatch_min_ms=t_dispatch,
                             f_gpu_peak_gflops=f_peak, sources={"b_peak_from": "test"})


class BoundaryCollapseTests(unittest.TestCase):
    """The model must *be* the roofline at the boundary parameter point."""

    def test_boundary_equals_roofline_total_time(self):
        base = baseline(f_peak=1234.5)
        params = nmc.boundary_params(base)
        for op in nmc.OPS:
            for tokens in (256, 4096, 65536):
                for selectivity in (0.01, 0.25, 0.50):
                    geometry = nmc.Geometry(tokens=tokens)
                    _, total, flops = nmc.traffic(op, geometry, selectivity)
                    _, expected = roofline.t_roofline_ms(
                        0.0, baseline=base, flops=flops, total_bytes=total)
                    got = nmc.t_nmc_ms(total, flops, params)
                    self.assertAlmostEqual(
                        got, expected, delta=1e-9,
                        msg=f"{op} tokens={tokens} sel={selectivity}: {got} != {expected}")

    def test_boundary_without_a_flop_calibration_still_collapses(self):
        base = baseline(f_peak=None)
        params = nmc.boundary_params(base)
        for op in ("full_block_scan", "block_scoring", "quant_dequant"):
            geometry = nmc.Geometry(tokens=4096)
            _, total, flops = nmc.traffic(op, geometry, 0.05)
            _, expected = roofline.t_roofline_ms(0.0, baseline=base, flops=flops,
                                                 total_bytes=total)
            self.assertAlmostEqual(nmc.t_nmc_ms(total, flops, params), expected, delta=1e-9)

    def test_boundary_is_reached_by_the_reported_parameter_grid(self):
        # m_bw = 1 is outside the 2/4/8 grid on purpose (it is the identity point), so the
        # collapse test also documents that the grid excludes it.
        self.assertNotIn(1.0, nmc.M_BW_GRID)
        base = baseline()
        self.assertEqual(nmc.boundary_params(base).m_bw, 1.0)


class MonotonicityTests(unittest.TestCase):
    def setUp(self):
        self.geometry = nmc.Geometry(tokens=4096)
        _, self.total, self.flops = nmc.traffic("quant_dequant", self.geometry, 0.05)

    def params(self, **kwargs) -> nmc.ModelParams:
        defaults = dict(m_bw=4.0, t_launch_us=5.0, alpha=1.0, b_host_peak_gbps=40.0,
                        f_nmc_gflops=100.0)
        defaults.update(kwargs)
        return nmc.ModelParams(**defaults)

    def test_time_strictly_decreases_with_higher_bandwidth_multiplier(self):
        times = [nmc.t_nmc_ms(self.total, self.flops, self.params(m_bw=m))
                 for m in sorted(nmc.M_BW_GRID)]
        for slower, faster in zip(times, times[1:]):
            self.assertGreater(slower, faster)

    def test_time_strictly_increases_with_launch_latency(self):
        times = [nmc.t_nmc_ms(self.total, self.flops, self.params(t_launch_us=t))
                 for t in sorted(nmc.T_LAUNCH_US_GRID)]
        for earlier, later in zip(times, times[1:]):
            self.assertLess(earlier, later)

    def test_time_strictly_increases_with_bytes_moved(self):
        times = [nmc.t_nmc_ms(total, 0.0, self.params())
                 for total in (0.0, 1e3, 1e6, 1e9)]
        for smaller, larger in zip(times, times[1:]):
            self.assertLess(smaller, larger)

    def test_time_strictly_decreases_with_alpha(self):
        times = [nmc.t_nmc_ms(self.total, self.flops, self.params(alpha=a))
                 for a in (0.25, 0.5, 0.75, 1.0)]
        for lower, higher in zip(times, times[1:]):
            self.assertGreater(lower, higher)

    def test_missing_calibration_is_an_error_not_a_zero(self):
        with self.assertRaises(ValueError):
            nmc.t_nmc_ms(1e6, 0.0, self.params(b_host_peak_gbps=0.0))


class TrafficAndGeometryTests(unittest.TestCase):
    def test_geometry_matches_the_documented_llama3_shape(self):
        geometry = nmc.Geometry()  # 4096 tokens, 32 layers, 8 KV heads, 128 head_dim, fp16
        self.assertEqual(geometry.blocks, 8192)
        self.assertEqual(geometry.block_bytes, 32 * 1024)
        self.assertEqual(geometry.pool_bytes, 256 * 1024 * 1024)

    def test_streaming_ops_ignore_selectivity(self):
        # scan and scoring walk every block; quant is coalesced *and* selection-dependent,
        # because it quantizes the selected blocks only (documented in §4).
        geometry = nmc.Geometry()
        for op in ("full_block_scan", "block_scoring"):
            low = nmc.traffic(op, geometry, 0.01)
            high = nmc.traffic(op, geometry, 0.50)
            self.assertEqual(low[1], high[1], op)
        self.assertGreater(nmc.traffic("quant_dequant", geometry, 0.50)[1],
                           nmc.traffic("quant_dequant", geometry, 0.01)[1])

    def test_irregular_ops_scale_with_selectivity(self):
        geometry = nmc.Geometry()
        low = nmc.traffic("gather_blocks", geometry, 0.01)[1]
        high = nmc.traffic("gather_blocks", geometry, 0.50)[1]
        self.assertGreater(high, low)

    def test_alpha_defaults_from_the_measured_anchor(self):
        self.assertEqual(nmc.alpha_for("full_block_scan"), 1.0)
        self.assertEqual(nmc.alpha_for("gather_blocks", calibrated_ratio=0.33), 0.33)
        self.assertEqual(nmc.alpha_for("gather_blocks", calibrated_ratio=None), 0.5)
        # An out-of-range anchor is never used as an efficiency.
        self.assertEqual(nmc.alpha_for("gather_blocks", calibrated_ratio=1.7), 0.5)


class BreakEvenTests(unittest.TestCase):
    def test_two_lines_cross_where_solved(self):
        model = nmc.Line(slope_ms_per_byte=1e-6, intercept_ms=0.05, n=2, r2=1.0)
        empirical = nmc.Line(slope_ms_per_byte=4e-6, intercept_ms=0.0, n=5, r2=0.99)
        # 0.05 + 1e-6 x = 4e-6 x  ->  x = 0.05 / 3e-6
        cross = nmc.breakeven_x(model, empirical, lower=1.0, upper=1e9)
        self.assertAlmostEqual(cross, 0.05 / 3e-6, places=6)
        self.assertAlmostEqual(model.at(cross), empirical.at(cross), places=9)

    def test_no_crossing_inside_the_measured_range_returns_none(self):
        # The crossing lies at a negative size (the model is slower for every x > 0).
        model = nmc.Line(slope_ms_per_byte=4e-6, intercept_ms=0.05, n=2, r2=1.0)
        empirical = nmc.Line(slope_ms_per_byte=1e-7, intercept_ms=0.0, n=5, r2=0.99)
        self.assertIsNone(nmc.breakeven_x(model, empirical, lower=1.0, upper=1e9))

    def test_fit_line_recovers_a_known_line(self):
        sizes = [1 << 20, 4 << 20, 16 << 20, 64 << 20]
        times = [0.1 + 2e-6 * s for s in sizes]
        fit = nmc.fit_line(sizes, times)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit.slope_ms_per_byte, 2e-6, places=15)
        self.assertAlmostEqual(fit.intercept_ms, 0.1, places=9)
        self.assertAlmostEqual(fit.r2, 1.0, places=12)

    def test_fit_line_needs_two_distinct_points(self):
        self.assertIsNone(nmc.fit_line([1 << 20], [1.0]))
        self.assertIsNone(nmc.fit_line([1 << 20, 1 << 20], [1.0, 2.0]))

    def test_rho_star_is_the_crossing_selectivity(self):
        geometry = nmc.Geometry(tokens=4096)
        params = nmc.ModelParams(m_bw=8.0, t_launch_us=1.0, alpha=0.5,
                                 b_host_peak_gbps=40.0, f_nmc_gflops=None)
        # Host times chosen so the crossing is known: model(rho) grows, host(rho) grows
        # faster, and the crossing sits between the two measured selectivities.
        fitted = nmc.fit_against_selectivity("gather_blocks", geometry, series=None,
                                             params=params)
        self.assertIsNotNone(fitted)
        model_intercept, model_slope = fitted
        host_low, host_high = 0.1, 1.0  # the host curve is flatter than the model's
        rho = nmc.rho_star("gather_blocks", geometry, params, host_low, host_high,
                           selectivity_low=0.01, selectivity_high=0.5)
        self.assertFalse(math.isnan(rho))
        self.assertGreater(rho, 0.01)
        self.assertLess(rho, 0.5)
        host_slope = (host_high - host_low) / (0.5 - 0.01)
        host_intercept = host_low - host_slope * 0.01
        self.assertAlmostEqual(model_intercept + model_slope * rho,
                               host_intercept + host_slope * rho, places=9)

    def test_rho_star_is_unavailable_for_ops_whose_traffic_ignores_selection(self):
        geometry = nmc.Geometry(tokens=4096)
        params = nmc.ModelParams(m_bw=4.0, t_launch_us=5.0, alpha=1.0,
                                 b_host_peak_gbps=40.0, f_nmc_gflops=None)
        self.assertIsNone(nmc.fit_against_selectivity("full_block_scan", geometry, None, params))


class LabelTests(unittest.TestCase):
    """A modelled number must never be mistakable for a measurement."""

    def calibration(self) -> nmc.Calibration:
        return nmc.Calibration(b_host_peak_gbps=40.0, b_host_peak_source="test",
                               random_over_sequential=0.4, baseline=baseline())

    def test_every_model_derived_column_is_labelled(self):
        table = nmc.modeled_nmc_table([], self.calibration(), baseline())
        self.assertFalse(table.empty)
        for column in table.columns:
            if column in IDENTITY_COLUMNS:
                continue
            self.assertIn(nmc.LABEL, column, f"unlabelled model column: {column}")

    def test_breakeven_table_columns_are_labelled(self):
        table = nmc.breakeven_table([], self.calibration(), baseline())
        self.assertFalse(table.empty)
        for column in table.columns:
            if column in IDENTITY_COLUMNS:
                continue
            self.assertIn(nmc.LABEL, column, f"unlabelled model column: {column}")

    def test_label_is_the_documented_string(self):
        self.assertEqual(nmc.LABEL, "Modeled NMC")

    def test_unavailable_calibration_is_reported_not_faked(self):
        empty = nmc.Calibration(b_host_peak_gbps=0.0, b_host_peak_source="unavailable",
                                random_over_sequential=None, baseline=None)
        table = nmc.modeled_nmc_table([], empty, None)
        self.assertIn(f"{nmc.LABEL} unavailable", table.columns[0])


class ContentionIngestTests(unittest.TestCase):
    def test_contention_table_reads_the_reported_ratios(self):
        import json
        import tempfile

        payload = {
            "schema": {"version": "1.1"},
            "scenario": {"label": "kv-scan-cpu-primary__random-read-aggressor"},
            "kv_primary": {"op": "full_block_scan", "backend": "cpu", "tokens": 1024,
                           "selectivity": 0.05},
            "ratios": [{"set": 0,
                        "roles": {"stream": "cpu-kv:scan", "baseline": 18.5,
                                  "concurrent": 9.5, "slowdown": 1.95,
                                  "secondary_slowdown": 1.5},
                        "clock_accounting": {"clock_expected_slowdown": 1.0,
                                             "unexplained_slowdown": 1.95}}],
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "scenario" / "contention.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
            table = nmc.contention_table(root)
        self.assertEqual(len(table), 1)
        self.assertEqual(table.loc[0, "op"], "full_block_scan")
        self.assertAlmostEqual(table.loc[0, "primary slowdown"], 1.95)
        self.assertAlmostEqual(table.loc[0, "unexplained_slowdown"], 1.95)
        self.assertEqual(table.loc[0, "primary stream"], "cpu-kv:scan")

    def test_no_contention_reports_yields_an_empty_frame(self):
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            table = nmc.contention_table(root)
        self.assertTrue(table.empty)


class InterpolationTests(unittest.TestCase):
    def test_interpolation_stays_inside_the_measured_range(self):
        series = nmc.Series(key="k", op="gather_blocks", sizes=[1 << 20, 1 << 24],
                            times=[0.5, 8.0], selectivities=[0.05], experiment_ids=["a", "b"])
        self.assertTrue(math.isnan(nmc.interpolate(series, 1 << 10)))
        self.assertTrue(math.isnan(nmc.interpolate(series, 1 << 30)))
        self.assertAlmostEqual(nmc.interpolate(series, 1 << 20), 0.5)
        mid = math.sqrt((1 << 20) * (1 << 24))
        self.assertAlmostEqual(nmc.interpolate(series, mid), 4.25, places=6)


if __name__ == "__main__":
    unittest.main()
