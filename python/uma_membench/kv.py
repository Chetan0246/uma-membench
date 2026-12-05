"""KV workload reporting and plots.

Reads ordinary experiment directories whose `metadata.json` carries a `kv` block
(written by `uma-bench kv`). Everything here is derived from the recorded fields —
no geometry, traffic number or bandwidth is recomputed from assumptions.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from . import stats
from .io import Experiment, iter_experiments

BANDWIDTH_METRIC = "effective_bandwidth_gbps"
TOTAL_METRIC = "total_traffic_gbps"


@dataclass(frozen=True)
class KvRow:
    experiment_id: str
    op: str
    dtype: str
    access: str
    tokens: int
    layers: int
    kv_heads: int
    head_dim: int
    block_tokens: int
    blocks: int
    selected_blocks: int
    pool_bytes: int
    block_bytes: int
    useful_bytes: int
    total_traffic_bytes: int
    threads: int
    useful_gbps_median: float
    useful_gbps_cv: float
    total_gbps_median: float
    elapsed_ms_median: float
    latency_us_median: float
    max_abs_error: float
    mean_abs_error: float
    validation: str


def _median(experiment: Experiment, metric: str) -> float:
    values = experiment.values(metric)
    if not values:
        return float("nan")
    return stats.median(values)


def _cv(experiment: Experiment, metric: str) -> float:
    values = experiment.values(metric)
    return stats.summarize(values)["cv"] if values else float("nan")


def is_kv(experiment: Experiment) -> bool:
    return "kv" in experiment.metadata


def load_kv(root: str | Path) -> list[Experiment]:
    experiments = [e for e in iter_experiments(root) if is_kv(e)]
    if not experiments:
        raise FileNotFoundError(f"no KV experiments under {root}")
    return experiments


def to_row(experiment: Experiment) -> KvRow:
    kv = experiment.metadata["kv"]
    geometry = kv["geometry"]
    traffic = kv["traffic"]
    validation = kv["validation"]
    return KvRow(
        experiment_id=experiment.id,
        op=kv["op"],
        dtype=kv["dtype"],
        access=kv["access"],
        tokens=geometry["tokens"],
        layers=geometry["layers"],
        kv_heads=geometry["kv_heads"],
        head_dim=geometry["head_dim"],
        block_tokens=geometry["block_tokens"],
        blocks=geometry["blocks"],
        selected_blocks=kv["selection"]["selected_blocks"],
        pool_bytes=geometry["pool_bytes"],
        block_bytes=geometry["block_bytes"],
        useful_bytes=traffic["useful_bytes"],
        total_traffic_bytes=traffic["total_traffic_bytes"],
        threads=int(experiment.metadata["workload"]["threads"]),
        useful_gbps_median=_median(experiment, BANDWIDTH_METRIC),
        useful_gbps_cv=_cv(experiment, BANDWIDTH_METRIC),
        total_gbps_median=_median(experiment, TOTAL_METRIC),
        elapsed_ms_median=_median(experiment, "elapsed_ms"),
        latency_us_median=_median(experiment, "latency_us_per_selection"),
        max_abs_error=_median(experiment, "max_abs_error"),
        mean_abs_error=_median(experiment, "mean_abs_error"),
        validation=str(validation.get("result", "?")),
    )


def rows(experiments: Iterable[Experiment]) -> list[KvRow]:
    return [to_row(e) for e in experiments]


def write_summary_csv(experiment_rows: Sequence[KvRow], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(KvRow.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in experiment_rows:
            writer.writerow([getattr(row, f) for f in fields])
    return path


def format_table(experiment_rows: Sequence[KvRow]) -> str:
    header = (f"{'op':<12} {'dtype':<5} {'access':<10} {'thr':>3} {'pool':>9} "
              f"{'useful':>9} {'total':>9} {'GB/s':>9} {'cv':>5} {'ms':>8} {'verify':<8}")
    lines = [header]
    for r in experiment_rows:
        lines.append(
            f"{r.op:<12} {r.dtype:<5} {r.access:<10} {r.threads:>3} "
            f"{r.pool_bytes / 2**20:>8.1f}M {r.useful_bytes / 2**20:>8.2f}M "
            f"{r.total_traffic_bytes / 2**20:>8.2f}M {r.useful_gbps_median:>9.3f} "
            f"{r.useful_gbps_cv:>5.3f} {r.elapsed_ms_median:>8.3f} {r.validation[:8]:<8}"
        )
    return "\n".join(lines)


def _plt():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("plotting needs matplotlib (pip install matplotlib)") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def canonical_per_op(experiment_rows: Sequence[KvRow]) -> list[KvRow]:
    """One row per operation: the first one recorded.

    A sample directory usually also holds access-pattern, dtype and thread-scaling
    variants of the same operation. Putting all of them on one categorical axis makes
    the figure unreadable and compares configurations as if they were operations, so
    this view keeps one representative per op; the variants have their own plots.
    """
    seen: dict[str, KvRow] = {}
    for row in experiment_rows:
        seen.setdefault(row.op, row)
    return list(seen.values())


def plot_operations(experiment_rows: Sequence[KvRow], outfile: str | Path) -> Path:
    """Useful vs total traffic per operation, plus the latency/error panels.

    Three panels because these operations are not comparable on one axis: most move
    bytes, top-k is a latency operation, and quantization reports error.
    """
    plt = _plt()
    canonical = canonical_per_op(experiment_rows)
    bandwidth_ops = [r for r in canonical
                     if not math.isnan(r.useful_gbps_median) and math.isnan(r.latency_us_median)]
    latency_ops = [r for r in canonical if not math.isnan(r.latency_us_median)]
    quant_ops = [r for r in canonical if not math.isnan(r.max_abs_error)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    labels = [f"{r.op}\n{r.dtype}, {r.access}" for r in bandwidth_ops]
    positions = range(len(bandwidth_ops))
    ax.bar([p - 0.2 for p in positions], [r.useful_gbps_median for r in bandwidth_ops], 0.4,
           label="useful bytes")
    ax.bar([p + 0.2 for p in positions], [r.total_gbps_median for r in bandwidth_ops], 0.4,
           label="total traffic")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("GB/s (median)")
    ax.set_title("Useful vs total memory traffic")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    ax = axes[1]
    if latency_ops:
        values = [r.latency_us_median for r in latency_ops]
        bars = ax.bar([f"{r.op}\n({r.blocks} blocks)" for r in latency_ops], values)
        for bar, value, row in zip(bars, values, latency_ops):
            ax.annotate(f"{value:.2f} µs\n{row.useful_bytes / 1024:.0f} KiB touched",
                        xy=(bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        ax.set_ylabel("µs per selection (median)")
        ax.set_title("Top-k: a latency operation")
        ax.set_ylim(0, max(values) * 1.35 if values else 1)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    else:
        ax.axis("off")

    ax = axes[2]
    if quant_ops:
        width = 0.35
        positions = range(len(quant_ops))
        ax.bar([p - width / 2 for p in positions], [r.max_abs_error for r in quant_ops], width,
               label="max |error|")
        ax.bar([p + width / 2 for p in positions], [r.mean_abs_error for r in quant_ops], width,
               label="mean |error|")
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"{r.op}\n({r.dtype})" for r in quant_ops], fontsize=8)
        ax.set_title("Quantize/dequantize error")
        ax.set_ylabel("absolute error (element units)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
    else:
        ax.axis("off")

    fig.suptitle("KV operations (one representative configuration per operation): "
                 "useful vs total traffic, top-k latency, quantization error")
    fig.tight_layout()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_access_patterns(experiment_rows: Sequence[KvRow], outfile: str | Path) -> Path:
    """Useful bandwidth by access pattern, grouped per operation."""
    plt = _plt()
    patterns = ["sequential", "strided", "random"]
    ops = sorted({r.op for r in experiment_rows})
    fig, ax = plt.subplots(figsize=(8, 4.4))

    width = 0.8 / max(len(patterns), 1)
    for index, pattern in enumerate(patterns):
        xs, ys = [], []
        for slot, op in enumerate(ops):
            for r in experiment_rows:
                if r.op == op and r.access == pattern and not math.isnan(r.useful_gbps_median):
                    xs.append(slot + index * width)
                    ys.append(r.useful_gbps_median)
                    break
        if xs:
            ax.bar(xs, ys, width, label=pattern)
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(ops))])
    ax.set_xticklabels(ops, fontsize=8)
    ax.set_ylabel("useful GB/s (median)")
    ax.set_title("Access pattern effect per operation")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_thread_scaling(experiment_rows: Sequence[KvRow], outfile: str | Path) -> Path:
    """useful GB/s vs thread count, one line per operation."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for op in sorted({r.op for r in experiment_rows}):
        series = sorted((r for r in experiment_rows if r.op == op), key=lambda r: r.threads)
        points = [(r.threads, r.useful_gbps_median) for r in series
                  if not math.isnan(r.useful_gbps_median)]
        if len(points) < 2:
            continue
        ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=op)
    ax.set_xlabel("worker threads")
    ax.set_ylabel("useful GB/s (median)")
    ax.set_title("Thread scaling per operation")
    ax.grid(True, alpha=0.3)
    ax.legend()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile
