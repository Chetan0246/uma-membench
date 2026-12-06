"""Tests for the IEEE CAL figure pipeline (M7).

The fixtures here are **synthetic and say so** (`"synthetic": true`): they exist to exercise
the code paths, never to produce a number anyone could mistake for a measurement. What is
asserted is exactly what the spec requires of the figures:

* all four figures are produced from a complete dataset (and skipped with a reason from an
  incomplete one);
* each PDF page is exactly the declared column width (3.5 in single, 7.16 in double);
* no text artist falls outside the canvas (the save path refuses clipped text);
* the palette is Okabe-Ito and every font is >= 8 pt;
* the Modeled NMC figures carry the "Modeled NMC" label in their title.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from umb_analysis import nmc_model as nmc  # noqa: E402
from umb_analysis import paper_figures as pf  # noqa: E402

TOKENS = (256, 1024, 4096)
SELECTIVITIES = (0.05, 0.25)
OPS = ("full_block_scan", "gather_blocks", "quant_dequant")


LAYERS = 32
KV_HEADS = 8
HEAD_DIM = 128
BLOCK_TOKENS = 16


def _metadata(experiment_id: str, *, backend: str, op: str, tokens: int, selectivity: float,
              blocks: int, block_bytes: int, memory_mode: str) -> dict:
    pool = blocks * block_bytes
    k = max(1, int(round(selectivity * blocks)))
    return {
        "synthetic": True,
        "experiment": {"id": experiment_id, "name": "fixture",
                       "started_utc": "2026-01-01T00:00:00Z", "status": "complete"},
        "backend": {"requested": backend, "selected": backend, "threads": 4},
        "workload": {"name": f"kv_{op}", "pattern": "sequential", "working_set_bytes": pool,
                     "stride_bytes": block_bytes, "threads": 4,
                     "warmup_repetitions": 1, "measured_repetitions": 6},
        "hardware": {"cpu": {"model_name": "fixture-cpu", "family": "26", "model": "117"},
                     "kernel": "fixture-kernel"},
        "software": {"march": "x86-64-v3", "compiler": "fixture-cc"},
        "gpu": {"device_name": "AMD Radeon 780M Graphics (RADV PHOENIX)",
                "device_type": "integrated_gpu", "driver_name": "radv",
                "memory_mode": memory_mode},
        "kv": {
            "op": op,
            "dtype": "fp16",
            "access": "sequential",
            "fp16_conv": "f16c",
            "geometry": {"tokens": tokens, "layers": LAYERS, "kv_heads": KV_HEADS,
                         "head_dim": HEAD_DIM, "block_tokens": BLOCK_TOKENS, "blocks": blocks,
                         "pool_bytes": pool, "block_bytes": block_bytes},
            "selection": {"selected_blocks": k, "selection_ratio": selectivity},
            "traffic": {"useful_bytes": pool, "total_traffic_bytes": pool,
                        "definition": "fixture"},
            "validation": {"enabled": True, "result": "match"},
        },
    }


def _raw(path: Path, times: list[float], rates: list[float]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["experiment_id", "timestamp_utc", "phase", "run_index", "thread_id",
                         "backend", "workload", "pattern", "working_set_bytes", "stride_bytes",
                         "threads", "metric", "value", "unit"])
        for index, (time_ms, rate) in enumerate(zip(times, rates)):
            for metric, value, unit in (("elapsed_ms", time_ms, "ms"),
                                        ("effective_bandwidth_gbps", rate, "GB/s"),
                                        ("kernel_bandwidth_gbps", rate, "GB/s")):
                writer.writerow(["fixture", "2026-01-01T00:00:00Z", "measured", index, -1,
                                 "cpu", "kv", "sequential", 0, 0, 1, metric, value, unit])


def _geometry(tokens: int) -> tuple[int, int]:
    """(blocks, block_bytes) for the Llama-3-8B-like fixture shape (fp16 storage).

    The block count matters: `selected = round(rho * blocks)` means a tiny pool would make
    the *achieved* selectivity (and therefore the series key) differ per working set.
    """
    blocks_per_layer = -(-tokens // BLOCK_TOKENS)
    return (LAYERS * blocks_per_layer,
            BLOCK_TOKENS * KV_HEADS * HEAD_DIM * 2)


def build_fixture(root: Path, *, complete: bool = True) -> None:
    counter = 0
    for backend, mode in (("cpu", "zero-copy"), ("vulkan", "zero-copy"),
                          ("vulkan", "staged")):
        for op in OPS:
            for selectivity in SELECTIVITIES:
                for tokens in (TOKENS if complete else TOKENS[:1]):
                    counter += 1
                    blocks, block_bytes = _geometry(tokens)
                    experiment_id = f"kv-{op}-t{tokens}-sel{selectivity}-{backend}-{mode}"
                    directory = root / experiment_id
                    directory.mkdir(parents=True)
                    metadata = _metadata(experiment_id, backend=backend, op=op,
                                         tokens=tokens, selectivity=selectivity,
                                         blocks=blocks, block_bytes=block_bytes,
                                         memory_mode=mode)
                    (directory / "metadata.json").write_text(json.dumps(metadata),
                                                             encoding="utf-8")
                    # A fixture with a *known* structure: the CPU wins at small pools (no
                    # dispatch floor) and the iGPU wins at large ones (higher streaming
                    # rate), which is what the break-even figures are supposed to show.
                    pool = metadata["kv"]["geometry"]["pool_bytes"]
                    launch_ms = 0.0005 if backend == "cpu" else 0.06
                    rate_gbps = 25.0 if backend == "cpu" else 40.0
                    penalty = 2.5 if mode == "staged" else 1.0
                    # Never below 1: an operation cannot be cheaper than streaming the
                    # whole pool, or the fixture would contradict the GPU roofline.
                    selectivity_penalty = (1.0 + 2.0 * selectivity
                                           if op != "full_block_scan" else 1.0)
                    time_ms = launch_ms + (pool / (rate_gbps * 1e9) * 1e3
                                           * penalty * selectivity_penalty)
                    rate = pool / (time_ms * 1e6)
                    _raw(directory / "raw.csv", [time_ms] * 6, [rate] * 6)

    baseline = {"schema": "uma-membench/gpu-baseline/1.1",
                "measured_at": "2026-01-01T00:00:00Z", "sizes": "64MiB 256MiB",
                "b_gpu_peak_gbps": 42.0, "t_dispatch_min_ms": 0.06,
                "f_gpu_peak_gflops": None, "unavailable_reason": "",
                "sources": {"b_peak_from": "fixture"}}
    (root / "gpu_baseline.json").write_text(json.dumps(baseline), encoding="utf-8")

    # One contention report with a KV primary stream.
    scenario = root / "contention" / "fixture-scenario"
    scenario.mkdir(parents=True)
    payload = {"schema": {"version": "1.1"},
               "scenario": {"label": "fixture-scenario"},
               "kv_primary": {"op": "full_block_scan", "backend": "cpu", "tokens": 1024,
                              "selectivity": 0.05,
                              "reference_verification": "every KV pass is verified"},
               "ratios": [{"set": index,
                           "roles": {"stream": "cpu-kv:scan", "baseline": 20.0,
                                     "concurrent": 10.0, "slowdown": 2.0,
                                     "secondary_slowdown": 1.3},
                           "clock_accounting": {"clock_expected_slowdown": 1.1,
                                                "unexplained_slowdown": 1.8}}
                          for index in range(3)]}
    (scenario / "contention.json").write_text(json.dumps(payload), encoding="utf-8")


def pdf_page_in(path: Path) -> tuple[float, float]:
    box = re.search(rb"/MediaBox\s*\[([^\]]+)\]", path.read_bytes()).group(1)
    values = [float(v) for v in box.split()]
    return values[2] / 72.0, values[3] / 72.0


class FigurePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "dataset"
        cls.root.mkdir()
        build_fixture(cls.root, complete=True)
        cls.out = Path(cls.tmp.name) / "figures"
        cls.inputs = pf.load_inputs(cls.root, include_synthetic=True)
        cls.results = {result.key: result
                       for result in pf.build_all(cls.inputs.root, cls.out,
                                                  include_synthetic=True)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_four_figures_are_produced(self):
        for key, _builder in pf.BUILDERS:
            result = self.results[key]
            self.assertEqual(result.status, "ok", f"{key}: {result.reason}")
            for suffix in (".pdf", ".png"):
                self.assertTrue((self.out / f"{key}{suffix}").is_file(), f"{key}{suffix}")

    def test_pdf_pages_are_exactly_one_column_or_two_columns_wide(self):
        for key, _builder in pf.BUILDERS:
            width, height = pdf_page_in(self.out / f"{key}.pdf")
            expected = (pf.DOUBLE_COLUMN_IN if key in
                        ("fig1_op_taxonomy_efficiency", "fig4_nmc_breakeven_regions")
                        else pf.SINGLE_COLUMN_IN)
            self.assertAlmostEqual(width, expected, places=2, msg=key)
            self.assertGreater(height, 2.0, msg=key)

    def test_no_text_is_clipped(self):
        # _save raises on overflow; assert it again on the produced figures' axes labels is
        # not possible after close, so this checks the recorded status instead.
        for result in self.results.values():
            self.assertNotIn("clipped", result.reason.lower())

    def test_fonts_are_at_least_eight_points(self):
        pf._style()
        for key in ("font.size", "axes.labelsize", "axes.titlesize", "legend.fontsize"):
            self.assertGreaterEqual(matplotlib.rcParams[key], pf.MIN_FONT_PT, key)

    def test_palette_is_okabe_ito(self):
        expected = {"#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"}
        self.assertTrue(expected.issubset(set(pf.OKABE_ITO.values())))
        for colour in pf.OP_COLOURS.values():
            self.assertIn(colour, pf.OKABE_ITO.values())

    def test_nmc_figure_title_is_labelled(self):
        result = self.results["fig4_nmc_breakeven_regions"]
        self.assertIn(nmc.LABEL, result.title)
        self.assertIn(nmc.LABEL, result.reason)


class IncompleteDatasetTests(unittest.TestCase):
    def test_missing_series_is_skipped_with_a_reason_not_faked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            build_fixture(root, complete=False)  # one working set: no fits possible
            inputs = pf.load_inputs(root, include_synthetic=True)
            results = {r.key: r for r in pf.build_all(inputs.root, Path(tmp) / "figures",
                                                      include_synthetic=True)}
        for key in ("fig2_cpu_vs_gpu_breakeven", "fig4_nmc_breakeven_regions"):
            self.assertEqual(results[key].status, "skipped")
            self.assertTrue(results[key].reason)
        # fig1 needs two working sets per operation, so it is skipped as well.
        self.assertEqual(results["fig1_op_taxonomy_efficiency"].status, "skipped")
        # fig3 only needs a contention report, which the fixture always provides.
        self.assertEqual(results["fig3_uma_contention_shift"].status, "ok")


class FigureFailureTests(unittest.TestCase):
    def test_a_failing_builder_becomes_a_skipped_result(self):
        original = pf.BUILDERS
        pf.BUILDERS = (("broken", lambda *a, **k: 1 / 0),)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "dataset"
                root.mkdir()
                build_fixture(root)
                results = pf.build_all(root, Path(tmp) / "figures", include_synthetic=True)
        finally:
            pf.BUILDERS = original
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "skipped")
        self.assertIn("figure failed", results[0].reason)


if __name__ == "__main__":
    unittest.main()
