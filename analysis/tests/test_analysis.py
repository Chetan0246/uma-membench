"""Tests for the analysis pipeline.

Run with:  python3 -m unittest discover -s analysis/tests

Two datasets are used:
  * ``analysis/tests/data/SYNTHETIC_DEMO`` — formula-generated, clearly labelled, two
    provenance groups. Hermetic: works without any measurement on the machine.
  * ``samples/`` — the repository's real saved experiments, when present. Those tests are
    skipped on a checkout that does not ship them.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
REPO = ANALYSIS.parent
sys.path.insert(0, str(ANALYSIS))

from umb_analysis import figures as figures_mod  # noqa: E402
from umb_analysis import loader, report, summary  # noqa: E402

SYNTHETIC = HERE / "data" / "SYNTHETIC_DEMO"
SAMPLES = REPO / "samples"


class LoaderTests(unittest.TestCase):
    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_synthetic_data_is_excluded_by_default(self):
        dataset = loader.load_dataset(SYNTHETIC)
        self.assertEqual(dataset.experiments, [])
        self.assertTrue(dataset.excluded_synthetic)
        self.assertTrue(all("SYNTHETIC" in p.name for p in dataset.excluded_synthetic))

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_synthetic_data_is_flagged_when_included(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        self.assertGreater(len(dataset.experiments), 10)
        self.assertTrue(dataset.has_synthetic())
        self.assertTrue(all(e.synthetic for e in dataset.experiments))

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_provenance_groups_are_kept_separate(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        groups = dataset.by_provenance()
        self.assertEqual(len(groups), 2)
        labels = dataset.provenance_labels()
        self.assertTrue(all(label.startswith(key) for key, label in labels.items()))
        self.assertEqual(len({label for label in labels.values()}), 2)

    def test_missing_input_directory_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            loader.load_dataset(Path(tempfile.gettempdir()) / "definitely-not-a-results-dir")

    @unittest.skipUnless((SAMPLES / "kv").is_dir(), "saved samples not present")
    def test_real_samples_are_not_synthetic(self):
        dataset = loader.load_dataset(SAMPLES)
        self.assertGreater(len(dataset.experiments), 10)
        self.assertFalse(dataset.has_synthetic())


class StatisticsTests(unittest.TestCase):
    def test_describe_matches_hand_computation(self):
        stats = summary.describe([1.0, 2.0, 3.0, 4.0, 5.0], "GB/s")
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 3.0)
        self.assertAlmostEqual(stats["median"], 3.0)
        self.assertAlmostEqual(stats["stdev"], 2.5 ** 0.5)  # sample stdev (n-1)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["max"], 5.0)
        self.assertEqual(stats["unit"], "GB/s")
        self.assertAlmostEqual(stats["cv"], stats["stdev"] / 3.0)

    def test_outliers_are_counted_not_removed(self):
        values = [10.0, 10.1, 9.9, 10.05, 100.0]
        stats = summary.describe(values)
        self.assertEqual(stats["n"], 5)          # nothing dropped
        self.assertEqual(stats["max"], 100.0)    # the outlier is still in min/max
        self.assertGreaterEqual(stats["outliers_iqr"], 1)

    def test_empty_series_is_nan_not_zero(self):
        stats = summary.describe([])
        self.assertEqual(stats["n"], 0)
        self.assertNotEqual(stats["median"], stats["median"])  # NaN

    def test_prepare_and_finalize_rows_are_excluded(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        experiment = dataset.experiments[0]
        self.assertIn("alloc_ms", set(experiment.raw["metric"]))
        self.assertNotIn("alloc_ms", experiment.metrics())


class ComparisonTests(unittest.TestCase):
    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_insufficient_data_is_reported_with_a_reason(self):
        # A dataset with a single experiment cannot support any sweep comparison.
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        one = dataset.experiments[:1]
        comparison = summary.ws_vs_throughput(one)
        self.assertFalse(comparison.ok)
        self.assertIn("found", comparison.reason)

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_all_comparisons_are_available_on_the_demo_dataset(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparisons = summary.all_comparisons(group)
        by_name = {c.name: c for c in comparisons}
        for name in ("working_set_vs_throughput", "working_set_vs_latency",
                     "access_pattern_comparison", "stride_vs_throughput",
                     "threads_vs_throughput", "backend_comparison", "interference",
                     "kv_comparison"):
            self.assertTrue(by_name[name].ok, f"{name}: {by_name[name].reason}")

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_sweep_series_are_sorted_and_labelled_with_experiment_ids(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparison = summary.ws_vs_throughput(group)
        self.assertTrue(comparison.ok)
        sizes = comparison.table["working_set_bytes"].tolist()
        self.assertEqual(sizes, sorted(sizes))
        self.assertTrue(all("experiment_id" in row for row in comparison.table.to_dict("records")))

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_interference_matches_hand_computation(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparison = summary.interference_table(group)
        self.assertTrue(comparison.ok)
        row = comparison.table.iloc[0]
        # synthetic: cpu 22.0 alone -> 11.0 concurrent; gpu 2.0 -> 1.8
        self.assertAlmostEqual(row["cpu_slowdown"], 2.0, places=6)
        self.assertAlmostEqual(row["gpu_slowdown"], 2.0 / 1.8, places=6)
        self.assertAlmostEqual(row["combined_effective_gbps"], 12.8, places=6)
        self.assertAlmostEqual(row["interference_ratio"], 12.8 / 24.0, places=6)

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_kv_comparison_separates_useful_from_total_traffic(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparison = summary.kv_comparison(group)
        self.assertTrue(comparison.ok)
        quant = comparison.table[comparison.table["op"] == "quant_dequant"].iloc[0]
        self.assertLess(quant["useful_gbps"], quant["total_gbps"])
        topk = comparison.table[comparison.table["op"] == "topk_selection"].iloc[0]
        self.assertFalse(math.isnan(topk["latency_us"]))     # latency is defined
        self.assertTrue(math.isnan(topk["useful_gbps"]))     # throughput is not


class AuditRegressionTests(unittest.TestCase):
    """Regression tests for problems found in the research-validity audit."""

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_backend_comparison_refuses_unmatched_configurations(self):
        # Craft two "backend" experiments with the same workload but different working
        # sets: comparing them would be meaningless, so the comparison must refuse.
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        memory = [e for e in group if e.kind == "memory" and e.workload == "sequential_read"]
        self.assertGreaterEqual(len(memory), 2)
        base, other = memory[0], memory[1]
        self.assertNotEqual(base.working_set_bytes, other.working_set_bytes)
        # Fake a second backend on one of them, keeping the working set different.
        other.metadata["backend"]["selected"] = "vulkan"
        comparison = summary.backend_comparison([base, other])
        self.assertFalse(comparison.ok)
        self.assertIn("no matching workload/size pair", comparison.reason)

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_interference_table_states_the_counted_byte_convention(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparison = summary.interference_table(group)
        self.assertTrue(comparison.ok)
        note = comparison.table["counted_bytes_note"].iloc[0]
        self.assertIn("not a DRAM or hardware total", note)
        self.assertIn("8 B/element", note)
        self.assertIn("4 B/node", note)

    def test_reproduction_commands_include_the_defining_settings(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        kv = next(e for e in dataset.experiments if e.kv and e.kv["op"] == "gather_blocks")
        command = report._repro_command(kv)
        self.assertIn("uma-bench kv", command)
        self.assertIn("--selected-blocks", command)
        self.assertIn("--force", command)
        contention = next(e for e in dataset.experiments if e.metadata.get("contention"))
        cc = report._repro_command(contention)
        self.assertIn("--sets", cc)
        self.assertIn("--order-seed", cc)

    @unittest.skipUnless((SAMPLES / "kv").is_dir(), "saved samples not present")
    def test_real_gpu_metadata_counts_words_not_elements(self):
        dataset = loader.load_dataset(SAMPLES)
        gpu = [e for e in dataset.experiments
               if e.backend == "vulkan" and e.kind == "memory"]
        if not gpu:
            self.skipTest("no GPU experiment in the saved samples")
        for experiment in gpu:
            workload = experiment.metadata["workload"]
            nodes = workload["working_set_bytes"] // max(workload["stride_bytes"], 1)
            self.assertEqual(workload["bytes_transferred_per_pass"], nodes * 4,
                             f"{experiment.experiment_id} counts the CPU rule for a GPU run")


class FigureTests(unittest.TestCase):
    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_every_figure_reports_status_and_never_raises(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparisons = {c.name: c for c in summary.all_comparisons(group)}
        with tempfile.TemporaryDirectory() as tmp:
            results = figures_mod.build_all(comparisons, group, Path(tmp), 72)
        self.assertGreaterEqual(len(results), 9)
        for result in results:
            self.assertIn(result.status, {"ok", "skipped"})
            if result.status == "ok":
                self.assertIsNotNone(result.path)
                self.assertGreater(len(result.experiment_ids), 0)
            else:
                self.assertTrue(result.reason, f"{result.key} skipped without a reason")

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_figures_are_written_to_disk(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        group = next(iter(dataset.by_provenance().values()))
        comparisons = {c.name: c for c in summary.all_comparisons(group)}
        with tempfile.TemporaryDirectory() as tmp:
            results = figures_mod.build_all(comparisons, group, Path(tmp), 72)
            produced = [r for r in results if r.ok]
            self.assertGreaterEqual(len(produced), 8)
            for result in produced:
                self.assertTrue(result.path.is_file())
                self.assertGreater(result.path.stat().st_size, 1000)


class ReportTests(unittest.TestCase):
    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_report_has_the_required_sections(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        groups = dataset.by_provenance()
        comparisons = {key: summary.all_comparisons(value) for key, value in groups.items()}
        inventory = summary.inventory_table(dataset.experiments)
        metrics = summary.metrics_table(dataset.experiments)
        markdown = report.build_markdown(
            dataset, comparisons, {key: [] for key in groups}, metrics, inventory,
            input_path=str(SYNTHETIC), output_path="/tmp/out", generated_at="2000-01-01T00:00:00Z",
            versions={"pandas": "?", "matplotlib": "?", "numpy": "?", "pipeline": "?"})
        for heading in ("## 1. Experimental setup", "## 2. Hardware and software configuration",
                        "## 3. Workload definitions", "## 4. Measurement methodology",
                        "## 5. Results", "## 6. Limitations", "## 7. Reproduction",
                        "SYNTHETIC DATA INCLUDED"):
            self.assertIn(heading, markdown)
        # the difference between the two synthetic configurations must be visible
        self.assertIn("SYNTHETIC CPU A", markdown)
        self.assertIn("SYNTHETIC CPU B", markdown)
        self.assertIn("synthetic-v1", markdown)
        self.assertIn("synthetic-v2", markdown)

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_json_summary_is_machine_readable_and_complete(self):
        dataset = loader.load_dataset(SYNTHETIC, include_synthetic=True)
        groups = dataset.by_provenance()
        comparisons = {key: summary.all_comparisons(value) for key, value in groups.items()}
        payload = report.build_json(
            dataset, comparisons, {key: [] for key in groups}, input_path=str(SYNTHETIC),
            output_path="/tmp/out", generated_at="2000-01-01T00:00:00Z",
            versions={"pandas": "?", "matplotlib": "?", "numpy": "?", "pipeline": "?"})
        text = json.dumps(payload)
        self.assertIn("uma-membench/analysis/1.0", text)
        self.assertTrue(payload["synthetic_present"])
        self.assertEqual(len(payload["provenance"]), 2)
        self.assertIn("limitations", payload)
        self.assertIn("reproduction", payload)
        self.assertTrue(payload["reproduction"]["experiments"])
        # NaN must never be serialised as an invalid JSON literal
        json.loads(text)


class PipelineEndToEndTests(unittest.TestCase):
    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_cli_end_to_end(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("analyze", ANALYSIS / "analyze.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "reports"
            code = module.main(["--input", str(SYNTHETIC), "--output", str(out),
                                "--include-synthetic", "--dpi", "72", "--quiet"])
            self.assertEqual(code, 0)
            for name in ("report.md", "summary.json", "metrics_summary.csv", "inventory.csv",
                         "variability.csv", "figure_index.csv"):
                self.assertTrue((out / name).is_file(), name)
            self.assertTrue(any((out / "figures").glob("*.png")))
            payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["experiment_count"], 38)
            self.assertTrue(payload["synthetic_present"])
            self.assertEqual(len(payload["provenance"]), 2)

    @unittest.skipUnless(SYNTHETIC.is_dir(), "synthetic demo dataset not generated")
    def test_cli_refuses_synthetic_without_the_flag(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("analyze", ANALYSIS / "analyze.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            code = module.main(["--input", str(SYNTHETIC), "--output", tmp, "--quiet"])
        self.assertEqual(code, 3)  # no usable experiments: all synthetic were excluded


if __name__ == "__main__":
    unittest.main()
