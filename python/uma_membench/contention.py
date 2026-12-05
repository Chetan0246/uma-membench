"""Contention report layer: baselines vs the concurrent condition.

Consumes `contention.json` (written by the C++ driver) plus the per-condition
experiment directories, and produces:
  * a per-set ratio table with bootstrap confidence intervals computed from the raw
    per-repetition values (not from the summary medians alone),
  * an optional "robust" variant that excludes IQR outliers *without touching raw
    data* — the exclusion rule is written into the output file,
  * plots comparing baselines and the concurrent condition.

Nothing here is causal. A throughput ratio under co-execution is an association;
naming a resource would need hardware counters, which this platform does not grant
to the process (see docs/contention_methodology.md).
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from . import stats
from .io import load_experiment

PRIMARY_METRICS = {
    "cpu": ("effective_bandwidth_gbps", "latency_ns_per_access"),
    "gpu": ("useful_word_bandwidth_gbps",),
}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_report(results_dir: str | Path) -> dict:
    path = Path(results_dir) / "contention.json"
    if not path.is_file():
        raise FileNotFoundError(f"no contention.json in {results_dir}")
    report = json.loads(path.read_text(encoding="utf-8"))
    report["_dir"] = str(Path(results_dir))
    return report


def condition_ids(report: dict) -> dict[int, dict[str, str]]:
    """{set_index: {mode: experiment_id}}"""
    out: dict[int, dict[str, str]] = {}
    for cond in report.get("conditions", []):
        out.setdefault(int(cond["set_index"]), {})[cond["mode"]] = cond["experiment_id"]
    return out


def primary_metric_for(report: dict, stream: str) -> str:
    streams = report.get("streams", {})
    workload = streams.get(stream, {}).get("workload", "")
    if stream == "gpu":
        return "useful_word_bandwidth_gbps"
    if workload == "pointer-chase":
        return "latency_ns_per_access"
    return "effective_bandwidth_gbps"


def is_latency(report: dict) -> bool:
    return primary_metric_for(report, "cpu") == "latency_ns_per_access"


def condition_values(
    results_dir: str | Path, experiment_id: str, metric: str, *, backend: str | None = None
) -> list[float]:
    experiment = load_experiment(Path(results_dir) / experiment_id)
    return experiment.values(metric, backend=backend)


# ---------------------------------------------------------------------------
# outlier rule (documented, and never applied to the raw data)
# ---------------------------------------------------------------------------
IQR_RULE = (
    "IQR rule: exclude samples outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. Applied only to the "
    "derived 'robust' table; raw.csv and summary.csv are never modified."
)


def iqr_filter(values: Sequence[float]) -> tuple[list[float], list[float]]:
    """Returns (kept, excluded). Deterministic, no randomness."""
    if len(values) < 4:
        return list(values), []  # too few samples to define quartiles meaningfully
    ordered = sorted(values)
    q1 = stats.percentile(ordered, 0.25)
    q3 = stats.percentile(ordered, 0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = [v for v in values if lo <= v <= hi]
    excluded = [v for v in values if v < lo or v > hi]
    return kept, excluded


# ---------------------------------------------------------------------------
# ratios
# ---------------------------------------------------------------------------
@dataclass
class RatioEstimate:
    set_index: int
    cpu_baseline: float
    cpu_concurrent: float
    cpu_slowdown: float
    cpu_slowdown_ci: tuple[float, float]
    gpu_baseline: float
    gpu_concurrent: float
    gpu_slowdown: float
    gpu_slowdown_ci: tuple[float, float]
    combined_effective: float
    interference_ratio: float
    interference_ci: tuple[float, float]
    cpu_clock_ratio: float
    cpu_unexplained_slowdown: float
    latency_stream: bool


def _slowdown(base: Sequence[float], concurrent: Sequence[float], latency: bool) -> float:
    if not base or not concurrent:
        return float("nan")
    mb, mc = stats.median(base), stats.median(concurrent)
    if mb == 0 or mc == 0:
        return float("nan")
    return (mc / mb) if latency else (mb / mc)


def _bootstrap_ratio(
    base: Sequence[float],
    concurrent: Sequence[float],
    latency: bool,
    *,
    iterations: int = 2000,
    seed: int = 12345,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the slowdown ratio (medians, seeded)."""
    if len(base) < 2 or len(concurrent) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        bs = [base[rng.randrange(len(base))] for _ in base]
        cs = [concurrent[rng.randrange(len(concurrent))] for _ in concurrent]
        value = _slowdown(bs, cs, latency)
        if not math.isnan(value):
            estimates.append(value)
    if not estimates:
        return (float("nan"), float("nan"))
    estimates.sort()
    return (stats.percentile(estimates, 0.025), stats.percentile(estimates, 0.975))


def ratio_estimates(report: dict, *, robust: bool = False) -> list[RatioEstimate]:
    results_dir = Path(report["_dir"])
    ids = condition_ids(report)
    latency = is_latency(report)
    cpu_metric = primary_metric_for(report, "cpu")
    gpu_metric = primary_metric_for(report, "gpu")

    out: list[RatioEstimate] = []
    for set_index in sorted(ids):
        modes = ids[set_index]
        if "concurrent" not in modes:
            continue
        def values(mode: str, metric: str, backend: str) -> list[float]:
            if mode not in modes:
                return []
            data = condition_values(results_dir, modes[mode], metric, backend=backend)
            if robust:
                data, _ = iqr_filter(data)
            return data

        cpu_base = values("cpu_only", cpu_metric, "cpu")
        cpu_conc = values("concurrent", cpu_metric, "cpu")
        gpu_base = values("gpu_only", gpu_metric, "vulkan")
        gpu_conc = values("concurrent", gpu_metric, "vulkan")

        cpu_slow = _slowdown(cpu_base, cpu_conc, latency)
        gpu_slow = _slowdown(gpu_base, gpu_conc, False)
        cpu_ci = _bootstrap_ratio(cpu_base, cpu_conc, latency)
        gpu_ci = _bootstrap_ratio(gpu_base, gpu_conc, False)

        combined = float("nan")
        interference = float("nan")
        interference_ci = (float("nan"), float("nan"))
        if not latency and cpu_base and cpu_conc and gpu_base and gpu_conc:
            combined = stats.median(cpu_conc) + stats.median(gpu_conc)
            baseline_sum = stats.median(cpu_base) + stats.median(gpu_base)
            if baseline_sum:
                interference = combined / baseline_sum
                lo, hi = stats.bootstrap_ci(cpu_conc, seed=7)
                glo, ghi = stats.bootstrap_ci(gpu_conc, seed=11)
                interference_ci = ((lo + glo) / baseline_sum, (hi + ghi) / baseline_sum)

        cpu_base_med = stats.median(cpu_base) if cpu_base else float("nan")
        cpu_conc_med = stats.median(cpu_conc) if cpu_conc else float("nan")
        clock_ratio = float("nan")
        unexplained = float("nan")
        for row in report.get("ratios", []):
            if int(row.get("set", -1)) != set_index:
                continue
            clock = row.get("clock_accounting", {})
            clock_ratio = clock.get("cpu_clock_ratio", float("nan"))
            if clock.get("cpu_clock_expected_slowdown"):
                unexplained = cpu_slow / clock["cpu_clock_expected_slowdown"]

        out.append(
            RatioEstimate(
                set_index=set_index,
                cpu_baseline=cpu_base_med,
                cpu_concurrent=cpu_conc_med,
                cpu_slowdown=cpu_slow,
                cpu_slowdown_ci=cpu_ci,
                gpu_baseline=stats.median(gpu_base) if gpu_base else float("nan"),
                gpu_concurrent=stats.median(gpu_conc) if gpu_conc else float("nan"),
                gpu_slowdown=gpu_slow,
                gpu_slowdown_ci=gpu_ci,
                combined_effective=combined,
                interference_ratio=interference,
                interference_ci=interference_ci,
                cpu_clock_ratio=clock_ratio,
                cpu_unexplained_slowdown=unexplained,
                latency_stream=latency,
            )
        )
    return out


def across_sets(estimates: Iterable[RatioEstimate]) -> dict:
    """Run-to-run variability of the derived ratios (one value per set)."""
    values = list(estimates)
    if not values:
        return {}
    summary = {}
    for field in ("cpu_slowdown", "gpu_slowdown", "interference_ratio", "cpu_unexplained_slowdown"):
        samples = [getattr(v, field) for v in values if not math.isnan(getattr(v, field))]
        summary[field] = stats.summarize(samples) if samples else {"n": 0}
    return summary


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------
def write_ratio_csv(estimates: Sequence[RatioEstimate], path: str | Path, *, robust: bool) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "set",
                "cpu_baseline",
                "cpu_concurrent",
                "cpu_slowdown",
                "cpu_slowdown_ci_low",
                "cpu_slowdown_ci_high",
                "gpu_baseline",
                "gpu_concurrent",
                "gpu_slowdown",
                "gpu_slowdown_ci_low",
                "gpu_slowdown_ci_high",
                "combined_effective",
                "interference_ratio",
                "interference_ci_low",
                "interference_ci_high",
                "cpu_clock_ratio",
                "cpu_unexplained_slowdown",
                "latency_stream",
                "outlier_rule",
            ]
        )
        for e in estimates:
            writer.writerow(
                [
                    e.set_index,
                    e.cpu_baseline,
                    e.cpu_concurrent,
                    e.cpu_slowdown,
                    e.cpu_slowdown_ci[0],
                    e.cpu_slowdown_ci[1],
                    e.gpu_baseline,
                    e.gpu_concurrent,
                    e.gpu_slowdown,
                    e.gpu_slowdown_ci[0],
                    e.gpu_slowdown_ci[1],
                    e.combined_effective,
                    e.interference_ratio,
                    e.interference_ci[0],
                    e.interference_ci[1],
                    e.cpu_clock_ratio,
                    e.cpu_unexplained_slowdown,
                    int(e.latency_stream),
                    IQR_RULE if robust else "none (all measured repetitions used)",
                ]
            )
    return path


def write_report_json(report: dict, estimates: Sequence[RatioEstimate], path: str | Path, *,
                      robust: bool) -> Path:
    path = Path(path)
    payload = {
        "schema": "uma-membench/contention-analysis/1.0",
        "source": str(Path(report["_dir"]) / "contention.json"),
        "scenario": report.get("scenario", {}).get("label"),
        "causal_status": "association only: no PMU counters were available to attribute a "
        "resource, so no causal claim is made",
        "outliers": {
            "excluded": bool(robust),
            "rule": IQR_RULE if robust else "none",
            "raw_data_modified": False,
        },
        "per_set": [e.__dict__ for e in estimates],
        "across_sets": across_sets(estimates),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def _plt():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("plotting needs matplotlib (pip install matplotlib)") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_conditions(report: dict, outfile: str | Path) -> Path:
    """Grouped bars: baseline vs concurrent, for both streams.

    Error bars are the interquartile range of the measured repetitions, so the reader
    sees the spread rather than a single number.
    """
    plt = _plt()
    results_dir = Path(report["_dir"])
    ids = condition_ids(report)
    latency = is_latency(report)
    cpu_metric = primary_metric_for(report, "cpu")
    gpu_metric = primary_metric_for(report, "gpu")

    labels, cpu_base, cpu_conc, gpu_base, gpu_conc = [], [], [], [], []
    for set_index in sorted(ids):
        modes = ids[set_index]
        if "concurrent" not in modes or "cpu_only" not in modes:
            continue
        labels.append(f"set {set_index}")
        cpu_base.append(condition_values(results_dir, modes["cpu_only"], cpu_metric, backend="cpu"))
        cpu_conc.append(condition_values(results_dir, modes["concurrent"], cpu_metric, backend="cpu"))
        gpu_base.append(
            condition_values(results_dir, modes["gpu_only"], gpu_metric, backend="vulkan")
            if "gpu_only" in modes
            else []
        )
        gpu_conc.append(condition_values(results_dir, modes["concurrent"], gpu_metric, backend="vulkan"))

    if not labels:
        raise SystemExit("no concurrent condition found in the report")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    unit = "ns" if latency else "GB/s"

    def bars(ax, baseline, concurrent, title):
        positions = range(len(labels))
        width = 0.36
        for offset, series, label in (
            (-width / 2, baseline, "alone"),
            (width / 2, concurrent, "concurrent"),
        ):
            medians = [stats.median(v) if v else 0.0 for v in series]
            errs = [
                [
                    (stats.median(v) - min(v)) if v else 0.0,
                    (max(v) - stats.median(v)) if v else 0.0,
                ]
                for v in series
            ]
            ax.bar([p + offset for p in positions], medians, width, label=label, yerr=list(zip(*errs)) if any(sum(e) for e in errs) else None, capsize=3)
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    bars(axes[0], cpu_base, cpu_conc, f"CPU stream ({cpu_metric})")
    bars(axes[1], gpu_base, gpu_conc, f"GPU stream ({gpu_metric})")
    axes[0].set_ylabel(f"{cpu_metric} ({unit})")
    axes[1].set_ylabel("useful-word bandwidth (GB/s)")
    fig.suptitle("Concurrent vs alone (median, bars = min..max)")
    fig.tight_layout()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_ratios(report: dict, outfile: str | Path, *, robust: bool = False) -> Path:
    """Slowdown and interference per set, with clock ratio annotations."""
    plt = _plt()
    estimates = ratio_estimates(report, robust=robust)
    if not estimates:
        raise SystemExit("no concurrent condition found in the report")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    positions = list(range(len(estimates)))
    set_labels = [f"set {e.set_index}" for e in estimates]

    ax = axes[0]
    cpu = [e.cpu_slowdown for e in estimates]
    gpu = [e.gpu_slowdown for e in estimates]
    cpu_err = [[e.cpu_slowdown - e.cpu_slowdown_ci[0] for e in estimates],
               [e.cpu_slowdown_ci[1] - e.cpu_slowdown for e in estimates]]
    ax.bar([p - 0.18 for p in positions], cpu, 0.36, label="CPU slowdown",
           yerr=cpu_err if all(not math.isnan(v) for v in cpu_err[0] + cpu_err[1]) else None,
           capsize=3)
    ax.bar([p + 0.18 for p in positions], gpu, 0.36, label="GPU slowdown")
    ax.axhline(1.0, color="k", linewidth=1, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels(set_labels)
    ax.set_xlabel("set")
    ax.set_ylabel("slowdown factor (>=1 means slower)")
    ax.set_title("Slowdown vs the same stream alone", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    ax = axes[1]
    observed = [e.cpu_slowdown for e in estimates]
    clock_expected = [1.0 / e.cpu_clock_ratio if e.cpu_clock_ratio and not math.isnan(e.cpu_clock_ratio) else 1.0 for e in estimates]
    ax.bar([p - 0.18 for p in positions], observed, 0.36, label="observed CPU slowdown")
    ax.bar([p + 0.18 for p in positions], clock_expected, 0.36,
           label="expected from CPU clock ratio")
    ax.axhline(1.0, color="k", linewidth=1, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels(set_labels)
    ax.set_xlabel("set")
    ax.set_title("Clock accounting (first-order, not a model)", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.suptitle("Interference is an association; the right panel shows how much of it the "
                 "measured clock ratio already explains")
    fig.tight_layout()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


# ---------------------------------------------------------------------------
# cross-scenario matrix (thread sweep, access-pattern matrix, size sweep)
# ---------------------------------------------------------------------------
def load_scenarios(root: str | Path) -> list[dict]:
    """Every subdirectory of `root` that contains a contention.json."""
    root = Path(root)
    scenarios = []
    if (root / "contention.json").is_file():
        scenarios.append(load_report(root))
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "contention.json").is_file():
            scenarios.append(load_report(child))
    return scenarios


@dataclass
class ScenarioRow:
    scenario: str
    cpu_workload: str
    gpu_workload: str
    cpu_threads: int
    cpu_working_set: int
    gpu_working_set: int
    sets: int
    cpu_slowdown: float
    cpu_slowdown_ci_low: float
    cpu_slowdown_ci_high: float
    gpu_slowdown: float
    interference_ratio: float
    cpu_clock_ratio: float
    cpu_unexplained_slowdown: float
    latency_stream: bool


def scenario_rows(report: dict, *, robust: bool = False) -> ScenarioRow:
    estimates = ratio_estimates(report, robust=robust)
    streams = report.get("streams", {})
    usable = [e for e in estimates if not math.isnan(e.cpu_slowdown)]
    n = len(usable)
    cpu_slow = stats.median([e.cpu_slowdown for e in usable]) if usable else float("nan")
    gpu_slow = stats.median([e.gpu_slowdown for e in usable if not math.isnan(e.gpu_slowdown)]) if usable else float("nan")
    interf = stats.median([e.interference_ratio for e in usable if not math.isnan(e.interference_ratio)]) if usable else float("nan")
    clock = stats.median([e.cpu_clock_ratio for e in usable if not math.isnan(e.cpu_clock_ratio)]) if usable else float("nan")
    unexpl = stats.median([e.cpu_unexplained_slowdown for e in usable if not math.isnan(e.cpu_unexplained_slowdown)]) if usable else float("nan")
    ci_low = min((e.cpu_slowdown_ci[0] for e in usable if not math.isnan(e.cpu_slowdown_ci[0])), default=float("nan"))
    ci_high = max((e.cpu_slowdown_ci[1] for e in usable if not math.isnan(e.cpu_slowdown_ci[1])), default=float("nan"))
    return ScenarioRow(
        scenario=report.get("scenario", {}).get("label", "?"),
        cpu_workload=streams.get("cpu", {}).get("workload", "?"),
        gpu_workload=streams.get("gpu", {}).get("workload", "?"),
        cpu_threads=int(streams.get("cpu", {}).get("threads", 0)),
        cpu_working_set=int(streams.get("cpu", {}).get("working_set_bytes", 0)),
        gpu_working_set=int(streams.get("gpu", {}).get("working_set_bytes", 0)),
        sets=n,
        cpu_slowdown=cpu_slow,
        cpu_slowdown_ci_low=ci_low,
        cpu_slowdown_ci_high=ci_high,
        gpu_slowdown=gpu_slow,
        interference_ratio=interf,
        cpu_clock_ratio=clock,
        cpu_unexplained_slowdown=unexpl,
        latency_stream=is_latency(report),
    )


def write_scenario_matrix(scenarios: Sequence[dict], path: str | Path, *, robust: bool) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [scenario_rows(r, robust=robust) for r in scenarios]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([f.name for f in ScenarioRow.__dataclass_fields__.values()] + ["outlier_rule"])
        for row in rows:
            writer.writerow(list(row.__dict__.values()) + [IQR_RULE if robust else "none"])
    return path


def plot_scenario_matrix(scenarios: Sequence[dict], outfile: str | Path) -> Path:
    """CPU slowdown vs CPU thread count, per workload pair, with clock accounting."""
    plt = _plt()
    rows = [scenario_rows(r) for r in scenarios]
    if not rows:
        raise SystemExit("no scenarios found")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for gpu in sorted({r.gpu_workload for r in rows}):
        series = sorted((r for r in rows if r.gpu_workload == gpu and r.cpu_workload == "sequential-read"),
                        key=lambda r: r.cpu_threads)
        if not series:
            continue
        ax.plot([r.cpu_threads for r in series], [r.cpu_slowdown for r in series],
                marker="o", label=f"gpu={gpu}")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("CPU slowdown (>=1 slower)")
    ax.set_title("CPU slowdown vs CPU thread count")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    labels = [r.scenario for r in rows]
    observed = [r.cpu_slowdown for r in rows]
    expected = [1.0 / r.cpu_clock_ratio if r.cpu_clock_ratio and not math.isnan(r.cpu_clock_ratio) else 1.0 for r in rows]
    positions = range(len(rows))
    ax.bar([p - 0.2 for p in positions], observed, 0.4, label="observed")
    ax.bar([p + 0.2 for p in positions], expected, 0.4, label="expected from clock ratio")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1)
    ax.set_title("How much the measured clock ratio explains")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile
