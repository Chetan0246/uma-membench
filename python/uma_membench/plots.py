"""Plots. matplotlib is imported lazily so that the rest of the package works
without it (and so `--help` never fails on a headless machine without it)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from . import stats
from .io import Experiment


def _plt():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise SystemExit(
            "plotting needs matplotlib (pip install matplotlib, or use the "
            "`summary`/`verify` subcommands which are stdlib-only)"
        ) from exc
    matplotlib.use("Agg")  # headless: this project produces files, not windows
    import matplotlib.pyplot as plt

    return plt


def _series(experiments: Iterable[Experiment], metric: str, *, thread_id: int = -1):
    """(working_set_bytes, backend, values) for every experiment that has `metric`."""
    rows = []
    for experiment in experiments:
        values = experiment.values(metric, thread_id=thread_id)
        if values:
            rows.append((experiment.working_set_bytes, experiment.backend, experiment, values))
    return rows


def plot_metric_vs_working_set(
    experiments: Sequence[Experiment],
    metric: str,
    outfile: str | Path,
    *,
    title: str | None = None,
    log_x: bool = True,
) -> Path:
    """Mean with a bootstrap 95% CI per experiment, grouped by backend.

    Error bars are always drawn: a single-number bandwidth plot invites claims the
    underlying variance does not support.
    """
    plt = _plt()
    rows = _series(experiments, metric)
    if not rows:
        raise SystemExit(f"no experiment contains metric '{metric}'")

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for backend in sorted({row[1] for row in rows}):
        selected = sorted((row for row in rows if row[1] == backend), key=lambda r: r[0])
        xs = [row[0] / (1024 * 1024) for row in selected]
        ys = [stats.mean(row[3]) for row in selected]
        lows, highs = [], []
        for y, row in zip(ys, selected):
            lo, hi = stats.bootstrap_ci(row[3])
            lows.append(y - lo)
            highs.append(hi - y)
        ax.errorbar(xs, ys, yerr=[lows, highs], marker="o", capsize=3, label=backend)

    ax.set_xlabel("working set (MiB)")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} vs working set")
    if log_x:
        ax.set_xscale("log", base=2)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_repetition_spread(
    experiments: Sequence[Experiment], metric: str, outfile: str | Path
) -> Path:
    """Every measured repetition as a point.

    The purpose is to make instability visible: a small stdev with a drifting trend
    is a different problem from a large stdev with random scatter.
    """
    plt = _plt()
    rows = _series(experiments, metric)
    if not rows:
        raise SystemExit(f"no experiment contains metric '{metric}'")

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for index, (_, backend, experiment, values) in enumerate(rows):
        jitter = [index + (i - (len(values) - 1) / 2) * 0.02 for i in range(len(values))]
        ax.plot(jitter, values, "o", markersize=4, alpha=0.8)
        ax.plot([index - 0.25, index + 0.25], [stats.median(values)] * 2, "k-", linewidth=1.5)
        ax.annotate(
            experiment.id,
            xy=(index, max(values)),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=6,
            rotation=45,
        )

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"{row[3][0]:.0f}" for row in rows], fontsize=6)
    ax.set_xlabel("experiment (first value shown)")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric}: per-repetition spread (line = median)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def plot_backend_comparison(
    experiments: Sequence[Experiment], metric: str, outfile: str | Path
) -> Path:
    """Grouped bars: same working set, different backend.

    Only experiments that share (metric, working set, stride) are compared; mixing
    configurations in one bar chart is how wrong conclusions get published.
    """
    plt = _plt()
    rows = _series(experiments, metric)
    if not rows:
        raise SystemExit(f"no experiment contains metric '{metric}'")

    groups: dict[int, dict[str, list[float]]] = {}
    for size, backend, _, values in rows:
        groups.setdefault(size, {}).setdefault(backend, []).extend(values)

    sizes = sorted(groups)
    backends = sorted({b for group in groups.values() for b in group})
    width = 0.8 / max(len(backends), 1)

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for position, backend in enumerate(backends):
        xs, ys = [], []
        for slot, size in enumerate(sizes):
            values = groups[size].get(backend)
            if not values:
                continue
            xs.append(slot + position * width)
            ys.append(stats.mean(values))
        ax.bar(xs, ys, width=width, label=backend)

    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(sizes))])
    ax.set_xticklabels([f"{size / (1024 * 1024):.1f} MiB" for size in sizes], fontsize=8)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by backend")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile
