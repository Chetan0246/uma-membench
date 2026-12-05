"""Figures (matplotlib).

Every builder either returns a saved PNG **and** the experiment ids it used, or an
explicit "skipped" result with the reason. No figure is ever produced from data that
does not exist, and no axis is drawn without its unit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .loader import Experiment  # noqa: E402
from .summary import Comparison  # noqa: E402

#: Human labels for the metrics used on figure axes, with units.
METRIC_AXES = {
    "effective_bandwidth_gbps": ("effective bandwidth (GB/s = 10^9 B/s)", "GB/s"),
    "useful_word_bandwidth_gbps": ("useful-word bandwidth (GB/s = 10^9 B/s)", "GB/s"),
    "total_traffic_gbps": ("total traffic (GB/s = 10^9 B/s)", "GB/s"),
    "latency_ns_per_access": ("latency per access (ns)", "ns"),
    "latency_us_per_selection": ("top-k latency (µs per selection)", "µs"),
}


@dataclass
class FigureResult:
    key: str
    title: str
    path: Path | None = None
    status: str = "skipped"
    reason: str = ""
    experiment_ids: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.path is not None


def _mi(size_bytes: float) -> float:
    return float(size_bytes) / (1024.0 * 1024.0)


def _save(fig, out_dir: Path, name: str, dpi: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _skipped(key: str, title: str, reason: str) -> FigureResult:
    return FigureResult(key=key, title=title, status="skipped", reason=reason)


def _series(table: pd.DataFrame, keys: Sequence[str]) -> Iterable[tuple[dict, pd.DataFrame]]:
    """Group a comparison table by the given columns, keeping only series with >= 2 points.

    Columns that the comparison does not carry are dropped rather than raising: a missing
    grouping column must degrade the series, not lose the report.
    """
    if table is None or table.empty:
        return []
    keys = [k for k in keys if k in table.columns]
    if not keys:
        return []
    grouped = []
    for values, group in table.groupby(keys, sort=True, dropna=False):
        if len(group) < 2:
            continue
        grouped.append((dict(zip(keys, values if isinstance(values, tuple) else (values,))), group))
    return grouped


# ---------------------------------------------------------------------------
# 1 / 2. working-set sweeps
# ---------------------------------------------------------------------------
def _sweep_figure(comparison: Comparison, out_dir: Path, dpi: int, *, key: str, title: str,
                  metric_label: str, group_keys: Sequence[str]) -> FigureResult:
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)
    table = comparison.table
    metric = str(table["metric"].iloc[0])
    ylabel, _unit = METRIC_AXES.get(metric, (metric, ""))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    plotted = 0
    used: set[str] = set()
    # A series must vary *only* the swept field: grouping by the other configuration
    # fields keeps, say, a stride sweep from being drawn as a vertical line inside a
    # working-set plot.
    for values, group in _series(table, group_keys):
        group = group.sort_values("working_set_bytes")
        descriptor = ", ".join(f"{k}={v}" for k, v in values.items()
                               if k not in {"workload", "backend"})
        ax.plot([_mi(v) for v in group["working_set_bytes"]], group["median"], marker="o",
                label=f"{values['workload']} ({values['backend']}; {descriptor})")
        for _, row in group.iterrows():
            ax.annotate(f"n={int(row['n'])}", xy=(_mi(row["working_set_bytes"]), row["median"]),
                        xytext=(0, 4), textcoords="offset points", fontsize=6, ha="center")
        used.update(str(v) for v in group["experiment_id"])
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return _skipped(key, title,
                        "no configuration has at least two working-set sizes with this metric")
    ax.set_xlabel("working set (MiB)")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    text = ("points are medians over measured repetitions; 'n=' is the repetition count. "
            "Setup/verification phases excluded.")
    fig.text(0.01, 0.005, text, fontsize=6, color="0.35")
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok", experiment_ids=sorted(used))


def ws_vs_throughput(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    return _sweep_figure(comparison, out_dir, dpi, key="01_working_set_vs_throughput",
                         title="Working-set size vs throughput",
                         metric_label="effective bandwidth (GB/s)",
                         group_keys=["workload", "backend", "threads", "stride_bytes"])


def ws_vs_latency(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    return _sweep_figure(comparison, out_dir, dpi, key="02_working_set_vs_latency",
                         title="Working-set size vs latency (dependent loads)",
                         metric_label="latency per access (ns)",
                         group_keys=["workload", "backend", "threads", "stride_bytes"])


# ---------------------------------------------------------------------------
# 3. sequential vs random
# ---------------------------------------------------------------------------
def access_patterns(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    key, title = "03_sequential_vs_random", "Sequential vs strided vs random access"
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)

    table = comparison.table
    patterns = [c for c in table.columns if c.endswith("_median_gbps")]
    if not patterns:
        return _skipped(key, title, "no MEDIAN throughput columns in the comparison table")

    labels = [f"{_mi(s):g} MiB\n{t} thr" for s, t in zip(table["working_set_bytes"], table["threads"])]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.1 * len(labels)), 4.6))
    width = 0.8 / len(patterns)
    for index, column in enumerate(patterns):
        name = column.replace("_median_gbps", "")
        ax.bar([p + index * width for p in range(len(labels))], table[column], width,
               label=name)
    ax.set_xticks([p + 0.4 - width / 2 for p in range(len(labels))])
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("working set and thread count")
    ax.set_ylabel("effective bandwidth (GB/s = 10^9 B/s)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    path = _save(fig, out_dir, key, dpi)
    used = sorted({i for ids in table["experiment_ids"] for i in str(ids).split(",") if i})
    return FigureResult(key=key, title=title, path=path, status="ok", experiment_ids=used)


# ---------------------------------------------------------------------------
# 4 / 5. stride and thread sweeps
# ---------------------------------------------------------------------------
def stride_vs_throughput(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    key, title = "04_stride_vs_throughput", "Stride vs throughput"
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)
    table = comparison.table
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    used: set[str] = set()
    plotted = 0
    for values, group in _series(table, ["workload", "backend", "threads",
                                         "working_set_bytes"]):
        group = group.sort_values("stride_bytes")
        descriptor = ", ".join(f"{k}={v}" for k, v in values.items() if k != "workload")
        ax.plot(group["stride_bytes"], group["median"], marker="o",
                label=f"{values['workload']} ({descriptor})")
        used.update(str(v) for v in group["experiment_id"])
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return _skipped(key, title, "no configuration has at least two stride values")
    ax.set_xlabel("stride (bytes per access)")
    ax.set_ylabel("effective bandwidth (GB/s = 10^9 B/s)")
    ax.set_xscale("log", base=2)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.text(0.01, 0.005, "useful bytes per element are counted, so stride changes the counted "
                          "traffic as well as the access pattern (see docs/experiment_methodology.md)",
             fontsize=6, color="0.35")
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok", experiment_ids=sorted(used))


def threads_vs_throughput(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    key, title = "05_threads_vs_throughput", "Thread count vs throughput"
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)
    table = comparison.table
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    used: set[str] = set()
    plotted = 0
    for values, group in _series(table, ["workload", "backend", "working_set_bytes",
                                         "stride_bytes"]):
        group = group.sort_values("threads")
        descriptor = ", ".join(f"{k}={v}" for k, v in values.items()
                               if k not in {"workload", "backend"})
        ax.plot(group["threads"], group["median"], marker="o",
                label=f"{values['workload']} ({values['backend']}; {descriptor})")
        used.update(str(v) for v in group["experiment_id"])
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return _skipped(key, title, "no workload has at least two thread counts")
    ax.set_xlabel("worker threads")
    ax.set_ylabel("effective bandwidth (GB/s = 10^9 B/s)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok", experiment_ids=sorted(used))


# ---------------------------------------------------------------------------
# 6 / 7. CPU vs GPU vs concurrent, interference
# ---------------------------------------------------------------------------
def backend_comparison(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    key, title = "06_backend_comparison", "CPU-only vs GPU-only vs concurrent"
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)
    table = comparison.table
    if "mode" not in table.columns:
        # single-backend fallback: only aggregate CPU and GPU throughputs
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        by_backend = table.groupby("backend", sort=True)["median_gbps"].apply(list)
        labels = list(by_backend.index)
        ax.bar(labels, [max(v) if v else float("nan") for v in by_backend], 0.5)
        ax.set_ylabel("effective bandwidth (GB/s = 10^9 B/s)")
        ax.set_xlabel("backend")
        ax.set_title(title + " (best case per backend)")
        ax.grid(True, axis="y", alpha=0.3)
        fig.text(0.01, 0.005, "single-backend runs only: this is not a controlled concurrency "
                             "comparison; run 'uma-bench contention' for that.", fontsize=6,
                 color="0.35")
        path = _save(fig, out_dir, key, dpi)
        return FigureResult(key=key, title=title, path=path, status="ok",
                            experiment_ids=sorted(table["experiment_id"]))

    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * table["scenario"].nunique()), 4.6))
    labels, cpu_values, gpu_values = [], [], []
    for (scenario, set_index), group in table.groupby(["scenario", "set_index"], sort=True):
        modes = {row["mode"]: row for _, row in group.iterrows()}
        labels.append(f"{scenario}\nset {set_index}")
        cpu_values.append(modes.get("concurrent", {}).get("cpu_gbps")
                          if "concurrent" in modes else modes.get("cpu_only", {}).get("cpu_gbps"))
        gpu_values.append(
            (modes.get("concurrent", {}).get("gpu_gbps") if "concurrent" in modes
             else modes.get("gpu_only", {}).get("gpu_gbps"))
        )
        for mode, row in modes.items():
            if mode == "concurrent":
                continue
            cpu_values[-1] = cpu_values[-1] if cpu_values[-1] == cpu_values[-1] else row["cpu_gbps"]
    positions = range(len(labels))
    ax.bar([p - 0.2 for p in positions], cpu_values, 0.4, label="CPU stream (concurrent)")
    ax.bar([p + 0.2 for p in positions], gpu_values, 0.4, label="GPU stream (concurrent)")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("contention scenario")
    ax.set_ylabel("effective bandwidth (GB/s = 10^9 B/s)")
    ax.set_title(title + " — concurrent condition")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.text(0.01, 0.005, "CPU and GPU count different byte definitions; the bars are per-stream "
                          "effective rates, not a shared hardware limit.", fontsize=6, color="0.35")
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok",
                        experiment_ids=sorted(table["experiment_id"]))


def interference(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    key, title = "07_interference", "Interference: slowdown, combined rate, interference ratio"
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)
    table = comparison.table
    labels = [f"{str(s)[:28]}\nset {i}" for s, i in zip(table["scenario"], table["set_index"])]
    positions = range(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    width = 0.27
    ax.bar([p - width for p in positions], table["cpu_slowdown"], width,
           label="CPU throughput slowdown")
    ax.bar(list(positions), table["gpu_slowdown"], width, label="GPU throughput slowdown")
    ax.bar([p + width for p in positions], table["cpu_latency_ratio"], width,
           label="CPU latency ratio")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_xlabel("contention scenario")
    ax.set_ylabel("slowdown factor (× , ≥1 means slower than alone)")
    ax.set_title("Slowdown vs the same stream alone")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")

    ax = axes[1]
    ax.bar([p - 0.2 for p in positions], table["combined_effective_gbps"], 0.4,
           label="combined effective rate")
    ax2 = ax.twinx()
    ax2.plot(list(positions), table["interference_ratio"], "ko-", label="interference ratio")
    ax2.axhline(1.0, color="k", linestyle=":", linewidth=1)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax.set_xlabel("contention scenario")
    ax.set_ylabel("combined effective rate (GB/s = 10^9 B/s)")
    ax2.set_ylabel("interference ratio (× , 1.0 = no interference)")
    ax.set_title("Combined effective rate and interference ratio")
    ax.grid(True, axis="y", alpha=0.3)
    latency_rows = 0
    if "stream_kind" in table.columns:
        latency_rows = int((table["stream_kind"] == "latency").sum())
    note = ("association under co-execution, not a causal attribution "
            "(no PMU counters: see docs/contention_methodology.md §6)")
    if latency_rows:
        note += (f"\n{latency_rows} scenario(s) have a latency-type CPU stream: they show a "
                 "latency ratio and no combined rate (a latency cannot be added to a bandwidth).")
    fig.text(0.01, 0.01, note, fontsize=6, color="0.35")
    fig.suptitle(title)
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok",
                        experiment_ids=sorted(table["experiment_ids"].iloc[0].split(","))
                        if "experiment_ids" in table.columns else [])


# ---------------------------------------------------------------------------
# 8. KV operations
# ---------------------------------------------------------------------------
def kv_operations(comparison: Comparison, out_dir: Path, dpi: int) -> FigureResult:
    key, title = "08_kv_operations", "KV-shaped operations: useful vs total traffic"
    if not comparison.ok:
        return _skipped(key, title, comparison.reason)
    table = comparison.table.copy()
    bandwidth = table[table["latency_us"].isna()]
    latency = table[table["latency_us"].notna()]
    error = table[table["max_abs_error"].notna()]

    panels = 1 + (0 if latency.empty else 1) + (0 if error.empty else 1)
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 4.4), squeeze=False)
    ax = axes[0][0]
    if bandwidth.empty:
        ax.text(0.5, 0.5, "no bandwidth-bound KV operation in this dataset",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.axis("off")
    else:
        labels = [f"{r.op}\n{r.dtype}, {r.access[:3]}" for r in bandwidth.itertuples()]
        positions = range(len(labels))
        ax.bar([p - 0.2 for p in positions], bandwidth["useful_gbps"], 0.4, label="useful bytes")
        ax.bar([p + 0.2 for p in positions], bandwidth["total_gbps"].fillna(bandwidth["useful_gbps"]),
               0.4, label="total traffic")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("rate (GB/s = 10^9 B/s)")
        ax.set_title("useful vs total memory traffic")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    panel = 1
    if not latency.empty:
        ax = axes[0][panel]
        ax.bar([r.op for r in latency.itertuples()], latency["latency_us"])
        ax.set_ylabel("latency (µs per selection)")
        ax.set_title("top-k: a latency operation")
        ax.tick_params(axis="x", rotation=20, labelsize=7)
        ax.grid(True, axis="y", alpha=0.3)
        panel += 1
    if not error.empty:
        ax = axes[0][panel]
        positions = range(len(error))
        ax.bar([p - 0.2 for p in positions], error["max_abs_error"], 0.4, label="max |error|")
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"{r.op}\n{r.dtype}" for r in error.itertuples()], fontsize=7)
        ax.set_ylabel("absolute quantization error (element units)")
        ax.set_title("quantize/dequantize error")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(title)
    fig.text(0.01, 0.01, "synthetic KV buffers with a documented layout; not a validated model of "
                         "any real KV cache (docs/kv_workload_model.md §10)", fontsize=6,
             color="0.35")
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok",
                        experiment_ids=sorted(table["experiment_id"]))


# ---------------------------------------------------------------------------
# 9. run-to-run variability
# ---------------------------------------------------------------------------
def variability(experiments: Sequence[Experiment], out_dir: Path, dpi: int, *,
                metric: str = "effective_bandwidth_gbps",
                max_boxes: int = 24) -> FigureResult:
    key, title = "09_run_to_run_variability", "Run-to-run variability (raw repetitions)"
    series: list[tuple[str, list[float]]] = []
    for experiment in experiments:
        values = experiment.values(metric)
        if len(values) >= 2:
            label = experiment.experiment_id
            if len(label) > 34:
                label = label[:31] + "..."
            series.append((label, values))
    if not series:
        return _skipped(key, title,
                        f"no experiment has at least 2 measured repetitions of '{metric}'")
    series.sort(key=lambda item: float(pd.Series(item[1]).median()))
    truncated = len(series) > max_boxes
    series = series[-max_boxes:]

    fig, ax = plt.subplots(figsize=(max(8.0, 0.42 * len(series)), 5.0))
    ax.boxplot([values for _, values in series], tick_labels=[label for label, _ in series],
               showfliers=True, flierprops={"marker": ".", "markersize": 4})
    ax.set_xticklabels([label for label, _ in series], rotation=90, fontsize=6)
    ax.set_ylabel(METRIC_AXES.get(metric, (metric, ""))[0])
    ax.set_title(title + (f" — highest {max_boxes} of {len(series)} experiments" if truncated
                          else ""))
    ax.grid(True, axis="y", alpha=0.3)
    fig.text(0.01, 0.005, "every measured repetition is drawn (dots are fliers, i.e. samples "
                          "outside 1.5×IQR); nothing is removed from the underlying data",
             fontsize=6, color="0.35")
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok",
                        experiment_ids=[label for label, _ in series])


# ---------------------------------------------------------------------------
# 10. coverage / missing-data matrix
# ---------------------------------------------------------------------------
def coverage_matrix(comparisons: Sequence[Comparison], experiments: Sequence[Experiment],
                    out_dir: Path, dpi: int) -> FigureResult:
    key, title = "10_analysis_coverage", "Analysis coverage (what this dataset supports)"
    if not comparisons:
        return _skipped(key, title, "no comparisons were requested")
    rows = []
    for comparison in comparisons:
        rows.append({"analysis": comparison.name,
                     "status": "available" if comparison.ok else "insufficient data"})
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.0, 0.42 * len(table) + 1.8))
    colours = ["#2b8cbe" if s == "available" else "#d9d9d9" for s in table["status"]]
    ax.barh(range(len(table)), [1] * len(table), color=colours)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table["analysis"], fontsize=8)
    for index, row in table.iterrows():
        label = "available" if row["status"] == "available" else "insufficient data"
        ax.text(0.5, index, label, ha="center", va="center", fontsize=8,
                color="white" if row["status"] == "available" else "black")
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(experiments)} experiments in this dataset")
    ax.set_title(title)
    path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=path, status="ok",
                        experiment_ids=[e.experiment_id for e in experiments])


def build_all(comparisons: dict[str, Comparison], experiments: Sequence[Experiment],
              out_dir: Path, dpi: int) -> list[FigureResult]:
    """Runs every figure builder; each returns its own status."""
    results: list[FigureResult] = []
    builder_map = {
        "working_set_vs_throughput": ws_vs_throughput,
        "working_set_vs_latency": ws_vs_latency,
        "access_pattern_comparison": access_patterns,
        "stride_vs_throughput": stride_vs_throughput,
        "threads_vs_throughput": threads_vs_throughput,
        "backend_comparison": backend_comparison,
        "interference": interference,
        "kv_comparison": kv_operations,
    }
    for name, builder in builder_map.items():
        comparison = comparisons.get(name)
        if comparison is None:
            results.append(_skipped(name, name, "comparison not requested"))
            continue
        try:
            results.append(builder(comparison, out_dir, dpi))
        except Exception as exc:  # noqa: BLE001 - a broken figure must not lose the report
            results.append(_skipped(name, name, f"figure failed: {exc}"))
    results.append(variability(experiments, out_dir, dpi))
    results.append(coverage_matrix(list(comparisons.values()), experiments, out_dir, dpi))
    return results
