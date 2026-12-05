"""Tests for the analysis layer. Run with: python -m unittest discover python/tests

They use only the standard library so they run anywhere, and they deliberately
re-derive statistics by hand rather than trusting the implementation.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uma_membench import stats  # noqa: E402
from uma_membench.io import is_complete, load_all, load_experiment  # noqa: E402

METADATA = {
    "schema": {"name": "uma-membench/metadata", "version": "1.0"},
    "experiment": {"id": "test-1", "name": "unit", "started_utc": "2026-01-01T00:00:00.000000Z"},
    "backend": {"selected": "cpu"},
    "workload": {
        "name": "stream_read",
        "pattern": "sequential",
        "working_set_bytes": 4096,
        "stride_bytes": 64,
        "threads": 1,
        "warmup_repetitions": 1,
        "measured_repetitions": 3,
    },
}

RAW_HEADER = (
    "experiment_id,timestamp_utc,phase,run_index,thread_id,backend,workload,pattern,"
    "working_set_bytes,stride_bytes,threads,metric,value,unit\n"
)


def write_experiment(root: Path, values: list[float]) -> Path:
    directory = root / METADATA["experiment"]["id"]
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
    rows = []
    for phase, run_index, value in values:
        rows.append(
            f"test-1,2026-01-01T00:00:00.000000Z,{phase},{run_index},-1,cpu,stream_read,"
            f"sequential,4096,64,1,bandwidth_gbps,{value},GB/s\n"
        )
    (directory / "raw.csv").write_text(RAW_HEADER + "".join(rows), encoding="utf-8")
    summary = stats.summarize([v for phase, _, v in values if phase == "measured"])
    (directory / "summary.csv").write_text(
        "experiment_id,backend,workload,scope,thread_id,metric,unit,n,mean,median,stdev,min,max,"
        "p05,p95,p99,cv,outliers\n"
        f"test-1,cpu,stream_read,aggregate,-1,bandwidth_gbps,GB/s,{summary['n']},"
        f"{summary['mean']},{summary['median']},{summary['stdev']},{summary['min']},"
        f"{summary['max']},{summary['p05']},{summary['p95']},{summary['p99']},{summary['cv']},"
        f"{summary['outliers']}\n",
        encoding="utf-8",
    )
    return directory


class StatsTests(unittest.TestCase):
    def test_percentile_matches_linear_interpolation(self):
        self.assertAlmostEqual(stats.percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(stats.percentile([1, 2, 3, 4, 5], 0.25), 2.0)
        self.assertAlmostEqual(stats.percentile([1], 0.9), 1.0)

    def test_summary_matches_cpp_definitions(self):
        summary = stats.summarize([1, 2, 3, 4, 5])
        self.assertEqual(summary["n"], 5)
        self.assertAlmostEqual(summary["mean"], 3.0)
        self.assertAlmostEqual(summary["stdev"], 2.5 ** 0.5)  # sample stdev (n-1)
        self.assertAlmostEqual(summary["median"], 3.0)

    def test_empty_and_single_samples_do_not_raise(self):
        self.assertEqual(stats.summarize([])["n"], 0)
        single = stats.summarize([7.0])
        self.assertEqual(single["n"], 1)
        self.assertEqual(single["stdev"], 0.0)

    def test_bootstrap_is_seed_deterministic(self):
        values = [10.0, 11.0, 9.5, 10.5, 10.1]
        self.assertEqual(
            stats.bootstrap_ci(values, seed=7), stats.bootstrap_ci(values, seed=7)
        )

    def test_relative_difference_guards_zero(self):
        self.assertTrue(stats.relative_difference(0.0, 0.0) == 0.0)
        self.assertNotEqual(stats.relative_difference(0.0, 1.0), 0.0)


class IoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_only_measured_aggregate_values(self):
        write_experiment(self.root, [("warmup", 0, 1.0), ("measured", 0, 10.0), ("measured", 1, 12.0)])
        experiment = load_experiment(self.root / "test-1")
        self.assertEqual(experiment.values("bandwidth_gbps"), [10.0, 12.0])
        self.assertEqual(experiment.values("bandwidth_gbps", phase="warmup"), [1.0])
        self.assertEqual(experiment.backend, "cpu")
        self.assertEqual(experiment.working_set_bytes, 4096)

    def test_incomplete_directory_is_skipped(self):
        write_experiment(self.root, [("measured", 0, 1.0)])
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "raw.csv").write_text(RAW_HEADER, encoding="utf-8")  # no metadata.json
        self.assertFalse(is_complete(broken))
        self.assertEqual([e.id for e in load_all(self.root)], ["test-1"])

    def test_prepare_and_finalize_rows_never_leak_into_measurements(self):
        directory = self.root / "test-1"
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(json.dumps(METADATA), encoding="utf-8")
        rows = [
            "prepare,0,-1,bandwidth_gbps,",  # placeholder, replaced below
        ]
        del rows
        lines = []

        def row(phase, run_index, metric, value):
            return (
                f"test-1,2026-01-01T00:00:00.000000Z,{phase},{run_index},-1,cpu,stream_read,"
                f"sequential,4096,64,1,{metric},{value},unit\n"
            )

        lines.append(row("prepare", 0, "alloc_ms", 0.5))
        lines.append(row("prepare", 0, "init_ms", 1.5))
        lines.append(row("measured", 0, "effective_bandwidth_gbps", 10.0))
        lines.append(row("measured", 1, "effective_bandwidth_gbps", 12.0))
        lines.append(row("finalize", 0, "verify_ok", 1.0))
        (directory / "raw.csv").write_text(RAW_HEADER + "".join(lines), encoding="utf-8")

        experiment = load_experiment(directory)
        self.assertEqual(experiment.values("effective_bandwidth_gbps"), [10.0, 12.0])
        self.assertEqual(experiment.values("alloc_ms", phase="prepare"), [0.5])
        self.assertEqual(experiment.values("verify_ok", phase="finalize"), [1.0])

    def test_missing_metadata_raises(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            load_experiment(empty)


SAMPLE_CONTENTION = Path(__file__).resolve().parents[2] / "samples" / "contention"


class ContentionTests(unittest.TestCase):
    def test_iqr_filter_is_deterministic_and_conservative(self):
        from uma_membench.contention import iqr_filter

        values = [10.0, 10.1, 9.9, 10.05, 40.0]
        kept, dropped = iqr_filter(values)
        self.assertEqual(kept + dropped, [v for v in values if v in kept + dropped])
        self.assertIn(40.0, dropped)
        self.assertEqual(sorted(kept + dropped), sorted(values))
        # Fewer than 4 samples: no exclusion, because quartiles are meaningless.
        self.assertEqual(iqr_filter([1.0, 2.0, 99.0]), ([1.0, 2.0, 99.0], []))

    def test_slowdown_direction_depends_on_the_metric(self):
        from uma_membench.contention import _slowdown

        # medians: 20.5 / 10.5 -> 1.952; latency: 100.5 -> 150.5 -> 1.498
        self.assertAlmostEqual(_slowdown([20.0, 21.0], [10.0, 11.0], latency=False), 20.5 / 10.5, places=9)
        self.assertAlmostEqual(_slowdown([100.0, 101.0], [150.0, 151.0], latency=True), 150.5 / 100.5, places=9)
        empty = _slowdown([], [1.0], latency=False)
        self.assertTrue(math.isnan(empty))

    def test_bootstrap_ratio_is_seeded(self):
        from uma_membench.contention import _bootstrap_ratio

        a = _bootstrap_ratio([10.0, 11.0, 12.0], [5.0, 6.0, 7.0], False, seed=3)
        b = _bootstrap_ratio([10.0, 11.0, 12.0], [5.0, 6.0, 7.0], False, seed=3)
        self.assertEqual(a, b)
        self.assertLessEqual(a[0], a[1])

    def test_writes_ratio_csv_with_the_rule_stated(self):
        from uma_membench import contention as con

        estimate = con.RatioEstimate(
            set_index=0, cpu_baseline=20.0, cpu_concurrent=10.0, cpu_slowdown=2.0,
            cpu_slowdown_ci=(1.8, 2.2), gpu_baseline=2.0, gpu_concurrent=2.1, gpu_slowdown=0.95,
            gpu_slowdown_ci=(0.9, 1.0), combined_effective=12.1, interference_ratio=0.55,
            interference_ci=(0.5, 0.6), cpu_clock_ratio=0.6, cpu_unexplained_slowdown=1.2,
            latency_stream=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = con.write_ratio_csv([estimate], Path(tmp) / "ratios.csv", robust=True)
            text = path.read_text(encoding="utf-8")
            self.assertIn("outlier_rule", text)
            self.assertIn("IQR rule", text)
            self.assertIn("cpu_unexplained_slowdown", text)

    @unittest.skipUnless((SAMPLE_CONTENTION / "threads4-seq-cpu__seq-gpu" / "contention.json").is_file(),
                         "saved contention sample not present")
    def test_saved_sample_analysis(self):
        from uma_membench import contention as con

        report = con.load_report(SAMPLE_CONTENTION / "threads4-seq-cpu__seq-gpu")
        estimates = con.ratio_estimates(report)
        self.assertGreaterEqual(len(estimates), 1)
        for e in estimates:
            # The CPU stream is slower under GPU load in this scenario, and the CI brackets it.
            self.assertGreater(e.cpu_slowdown, 1.2)
            self.assertLessEqual(e.cpu_slowdown_ci[0], e.cpu_slowdown + 1e-9)
            self.assertGreaterEqual(e.cpu_slowdown_ci[1], e.cpu_slowdown - 1e-9)
            # Combined effective rate is the sum of the two concurrent medians.
            self.assertAlmostEqual(
                e.combined_effective, e.cpu_concurrent + e.gpu_concurrent, places=6
            )
        row = con.scenario_rows(report)
        self.assertEqual(row.cpu_threads, 4)
        self.assertEqual(row.cpu_workload, "sequential-read")

    def test_concurrent_raw_file_keeps_streams_separate(self):
        """A concurrent experiment has one elapsed_ms per stream; filtering by backend
        must not pool them (regression: verify used to pool and reported mismatches)."""
        directory = SAMPLE_CONTENTION / "threads4-seq-cpu__seq-gpu" / "threads4-seq-cpu__seq-gpu-concurrent-set0"
        if not (directory / "raw.csv").is_file():
            self.skipTest("saved contention sample not present")
        from uma_membench.io import load_experiment

        experiment = load_experiment(directory)
        cpu = experiment.values("elapsed_ms", backend="cpu")
        gpu = experiment.values("elapsed_ms", backend="vulkan")
        both = experiment.values("elapsed_ms")
        self.assertTrue(cpu and gpu)
        self.assertEqual(len(both), len(cpu) + len(gpu))
        # The streams measure different quantities; pooling them would be a bug.
        self.assertNotEqual(sorted(cpu), sorted(gpu))

    @unittest.skipUnless(SAMPLE_CONTENTION.is_dir(), "saved contention sample not present")
    def test_scenario_matrix_covers_the_sample(self):
        from uma_membench import contention as con

        scenarios = con.load_scenarios(SAMPLE_CONTENTION)
        self.assertGreaterEqual(len(scenarios), 5)
        threads = sorted(con.scenario_rows(r).cpu_threads for r in scenarios)
        self.assertIn(1, threads)
        self.assertIn(4, threads)
        self.assertIn(8, threads)


SAMPLE_KV = Path(__file__).resolve().parents[2] / "samples" / "kv"


@unittest.skipUnless((SAMPLE_KV / "kv-summary.csv").is_file(), "saved KV sample not present")
class KvReportTests(unittest.TestCase):
    def test_rows_carry_documented_geometry_and_traffic(self):
        from uma_membench import kv as kvmod

        rows = kvmod.rows(kvmod.load_kv(SAMPLE_KV))
        self.assertGreaterEqual(len(rows), 7)
        for row in rows:
            self.assertGreater(row.pool_bytes, 0)
            # useful <= total always, and equal unless there is an intermediate
            self.assertLessEqual(row.useful_bytes, row.total_traffic_bytes)
            if row.op in ("full_block_scan", "block_scoring", "gather_blocks", "copy_compact",
                          "metadata_traversal", "topk_selection"):
                self.assertEqual(row.useful_bytes, row.total_traffic_bytes)
            self.assertEqual(row.validation, "match")

    def test_quantization_reports_useful_below_total(self):
        from uma_membench import kv as kvmod

        rows = [r for r in kvmod.rows(kvmod.load_kv(SAMPLE_KV)) if r.op == "quant_dequant"]
        self.assertTrue(rows)
        for row in rows:
            self.assertLess(row.useful_bytes, row.total_traffic_bytes)
            self.assertGreater(row.max_abs_error, 0.0)

    def test_topk_is_latency_not_bandwidth(self):
        from uma_membench import kv as kvmod

        rows = [r for r in kvmod.rows(kvmod.load_kv(SAMPLE_KV)) if r.op == "topk_selection"]
        self.assertTrue(rows)
        for row in rows:
            self.assertGreater(row.latency_us_median, 0.0)
            self.assertLess(row.useful_bytes, 1024 * 1024)  # scores + selection only
            self.assertFalse(math.isnan(row.latency_us_median))


if __name__ == "__main__":
    unittest.main()
