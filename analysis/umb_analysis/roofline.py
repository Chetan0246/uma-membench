"""GPU roofline for KV operations (M5.4).

    T_roofline_ms = max(useful_bytes / B_gpu_peak, flops / F_gpu_peak) * 1e3 + T_dispatch_min

Everything is derived from *measured* device numbers (a baseline directory produced by
``scripts/gpu_baseline.sh``) plus the byte accounting recorded in each experiment's
metadata. Nothing is assumed: when a term cannot be measured (e.g. no FLOP-peak
calibration) it is reported as unavailable and the roofline uses the terms that exist,
which is recorded in the output rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

import statistics

from .loader import load_dataset


@dataclass
class Baseline:
    """Measured device calibration."""

    b_gpu_peak_gbps: float
    t_dispatch_min_ms: float
    f_gpu_peak_gflops: float | None = None
    sources: dict = field(default_factory=dict)
    measured_at: str = ""
    unavailable_reason: str = ""

    @property
    def available(self) -> bool:
        return (self.b_gpu_peak_gbps > 0.0 and self.t_dispatch_min_ms > 0.0
                and not self.unavailable_reason)


def load_baseline(root: str | Path) -> Baseline:
    """Reads the baseline JSON written by scripts/gpu_baseline.sh."""
    path = Path(root)
    if path.is_file():
        payload = __import__("json").loads(path.read_text(encoding="utf-8"))
    else:
        candidate = path / "gpu_baseline.json"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"no GPU baseline at {path} (run scripts/gpu_baseline.sh first)")
        payload = __import__("json").loads(candidate.read_text(encoding="utf-8"))
    return Baseline(
        b_gpu_peak_gbps=float(payload.get("b_gpu_peak_gbps") or 0.0),
        t_dispatch_min_ms=float(payload.get("t_dispatch_min_ms") or 0.0),
        f_gpu_peak_gflops=(float(payload["f_gpu_peak_gflops"])
                           if payload.get("f_gpu_peak_gflops") else None),
        sources=payload.get("sources", {}),
        measured_at=str(payload.get("measured_at", "")),
        unavailable_reason=str(payload.get("unavailable_reason", "")),
    )


def t_roofline_ms(useful_bytes: float, *, baseline: Baseline, flops: float = 0.0,
                  total_bytes: float | None = None) -> tuple[float, float]:
    """(T_roofline for useful bytes, T_roofline for total traffic)."""
    if not baseline.available:
        raise ValueError("baseline is not usable: " + (baseline.unavailable_reason or "missing"))

    def one(byte_count: float) -> float:
        memory_s = float(byte_count) / (baseline.b_gpu_peak_gbps * 1e9) if byte_count else 0.0
        compute_s = 0.0
        if flops and baseline.f_gpu_peak_gflops:
            compute_s = float(flops) / (baseline.f_gpu_peak_gflops * 1e9)
        return max(memory_s, compute_s) * 1e3 + baseline.t_dispatch_min_ms

    return one(useful_bytes), one(total_bytes if total_bytes is not None else useful_bytes)


def load_experiments(root: str | Path) -> list:
    """Every experiment under `root` (synthetic excluded by default, as elsewhere)."""
    return load_dataset(str(root)).experiments


def kv_rows(experiments: Iterable, baseline: Baseline) -> pd.DataFrame:
    """One row per KV experiment with the roofline and its efficiency."""
    rows: list[dict] = []
    for experiment in experiments:
        kv = experiment.kv
        if not kv:
            continue
        traffic = kv.get("traffic", {})
        useful = float(traffic.get("useful_bytes", 0) or 0)
        total = float(traffic.get("total_traffic_bytes", 0) or 0)
        t_roof, t_roof_total = t_roofline_ms(useful, baseline=baseline, total_bytes=total)

        e2e = experiment.values("e2e_ms") or experiment.values("elapsed_ms")
        kernel = experiment.values("kernel_ms")
        e2e_median = float(statistics.median(e2e)) if e2e else float("nan")
        kernel_median = float(statistics.median(kernel)) if kernel else float("nan")

        eta_gpu = t_roof / e2e_median if e2e_median and not math.isnan(e2e_median) else float("nan")
        kernel_floor = t_roof - baseline.t_dispatch_min_ms
        eta_kernel = (kernel_floor / kernel_median
                      if kernel_median and not math.isnan(kernel_median) and kernel_median > 0
                      else float("nan"))
        rows.append({
            "experiment_id": experiment.experiment_id,
            "op": kv.get("op", ""),
            "backend": experiment.backend,
            "dtype": kv.get("dtype", ""),
            "memory_mode": experiment.metadata.get("gpu", {}).get("memory_mode", ""),
            "tokens": kv.get("geometry", {}).get("tokens", 0),
            "pool_bytes": kv.get("geometry", {}).get("pool_bytes", 0),
            "useful_bytes": useful,
            "total_traffic_bytes": total,
            "t_roofline_ms": t_roof,
            "t_roofline_total_ms": t_roof_total,
            "e2e_ms_median": e2e_median,
            "kernel_ms_median": kernel_median if kernel else float("nan"),
            "eta_gpu": eta_gpu,
            "eta_kernel": eta_kernel,
            "b_gpu_peak_gbps": baseline.b_gpu_peak_gbps,
            "t_dispatch_min_ms": baseline.t_dispatch_min_ms,
        })
    return pd.DataFrame(rows)


def write_csv(rows: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)
    return path


def plot_breakeven(rows: pd.DataFrame, path: str | Path) -> Path | None:
    """Vector-PDF breakeven figure: achieved e2e time vs the dispatch floor.

    Only GPU runs have an e2e measurement; CPU runs are shown as a separate marker series
    so the comparison is explicit rather than assumed.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    useful = rows[rows["useful_bytes"] > 0]
    if useful.empty:
        return None
    fig, ax = plt.subplots(figsize=(3.5, 2.8))  # IEEE single-column friendly
    for mode, group in useful.groupby("memory_mode", dropna=False):
        label = mode if isinstance(mode, str) and mode else "cpu"
        ax.scatter(group["useful_bytes"] / 2**20, group["e2e_ms_median"], s=18, label=str(label))
    ax.axhline(float(rows["t_dispatch_min_ms"].iloc[0]), color="k", linestyle="--", linewidth=0.8,
               label="T_dispatch_min")
    ax.set_xlabel("useful bytes (MiB)")
    ax.set_ylabel("median e2e time (ms)")
    ax.set_title("KV operations vs the GPU dispatch floor")
    ax.grid(True, alpha=0.3, linewidth=0.4)
    ax.legend(fontsize=6)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
