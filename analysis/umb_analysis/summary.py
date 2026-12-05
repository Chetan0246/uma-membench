"""Summary statistics and derived comparisons (pandas).

Every statistic is recomputed from raw measured rows. Nothing is dropped: outliers are
*counted* (IQR rule) and the count is reported next to the statistics so a reader can
see how much of the distribution sits outside the fence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import pandas as pd

from .loader import Experiment


def _quantile(series: pd.Series, q: float) -> float:
    if len(series) == 0:
        return float("nan")
    return float(series.quantile(q))


def describe(series: Sequence[float], unit: str = "") -> dict:
    """n / mean / median / stdev / min / max / percentiles / cv / outlier count."""
    values = pd.Series([float(v) for v in series if not (isinstance(v, float) and math.isnan(v))])
    n = int(len(values))
    if n == 0:
        return {
            "n": 0, "mean": float("nan"), "median": float("nan"), "stdev": float("nan"),
            "min": float("nan"), "max": float("nan"), "p05": float("nan"),
            "p95": float("nan"), "p99": float("nan"), "cv": float("nan"),
            "outliers_iqr": 0, "unit": unit,
        }
    mean = float(values.mean())
    stdev = float(values.std(ddof=1)) if n > 1 else 0.0
    q1 = _quantile(values, 0.25)
    q3 = _quantile(values, 0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = int(((values < lo) | (values > hi)).sum()) if iqr > 0 else 0
    return {
        "n": n,
        "mean": mean,
        "median": float(values.median()),
        "stdev": stdev,
        "min": float(values.min()),
        "max": float(values.max()),
        "p05": _quantile(values, 0.05),
        "p95": _quantile(values, 0.95),
        "p99": _quantile(values, 0.99),
        "cv": (stdev / mean) if mean else 0.0,
        "outliers_iqr": outliers,
        "unit": unit,
    }


@dataclass
class Comparison:
    """A derived comparison that either has data or an explicit reason it does not."""

    name: str
    status: str            # "ok" | "insufficient"
    reason: str = ""
    table: pd.DataFrame | None = None
    experiment_ids: list[str] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def metrics_table(experiments: Iterable[Experiment]) -> pd.DataFrame:
    """Long table: one row per (experiment, backend, metric) with full statistics."""
    rows: list[dict] = []
    for experiment in experiments:
        frame = experiment.measured()
        if frame.empty:
            continue
        for (backend, metric, unit), group in frame.groupby(["backend", "metric", "unit"],
                                                            sort=True):
            stats = describe(group.sort_values("run_index")["value"].tolist(), str(unit))
            rows.append(
                {
                    "provenance": experiment.provenance,
                    "kind": experiment.kind,
                    "experiment_id": experiment.experiment_id,
                    "backend": backend,
                    "workload": experiment.workload,
                    "pattern": experiment.pattern,
                    "working_set_bytes": experiment.working_set_bytes,
                    "stride_bytes": experiment.stride_bytes,
                    "threads": experiment.threads,
                    "metric": metric,
                    "synthetic": experiment.synthetic,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def inventory_table(experiments: Iterable[Experiment]) -> pd.DataFrame:
    """One row per experiment: identity, configuration, and what it contains."""
    rows: list[dict] = []
    for experiment in experiments:
        metadata = experiment.metadata
        kv = metadata.get("kv") or {}
        contention = metadata.get("contention") or {}
        software = metadata.get("software", {})
        rows.append(
            {
                "experiment_id": experiment.experiment_id,
                "provenance": experiment.provenance,
                "kind": experiment.kind,
                "synthetic": experiment.synthetic,
                "backend": experiment.backend,
                "workload": experiment.workload,
                "pattern": experiment.pattern,
                "working_set_bytes": experiment.working_set_bytes,
                "stride_bytes": experiment.stride_bytes,
                "threads": experiment.threads,
                "warmup": experiment.warmup,
                "repetitions": experiment.repetitions,
                "metrics": ",".join(experiment.metrics()),
                "kv_op": kv.get("op", ""),
                "kv_dtype": kv.get("dtype", ""),
                "kv_fp16_conv": kv.get("fp16_conv", ""),
                "pin": (metadata.get("cpu_pin") or {}).get("policy", "none"),
                "contention_mode": contention.get("mode", ""),
                "contention_scenario": contention.get("scenario", ""),
                "march": software.get("march", ""),
                "compiler": software.get("compiler", ""),
                "started_utc": experiment.started_utc,
                "path": str(experiment.path),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# derived comparisons
# ---------------------------------------------------------------------------
THROUGHPUT = "effective_bandwidth_gbps"
GPU_THROUGHPUT = "useful_word_bandwidth_gbps"
LATENCY = "latency_ns_per_access"


def _series_for(experiment: Experiment, metric: str) -> list[float]:
    backend = "vulkan" if metric == GPU_THROUGHPUT else None
    return experiment.values(metric, backend=backend)


def _sweep(
    experiments: Sequence[Experiment],
    *,
    name: str,
    varying: str,
    metric: str,
    match: dict[str, object],
) -> Comparison:
    """Generic size/stride/thread sweep: same configuration, one field varying."""
    selected = [e for e in experiments if all(getattr(e, key) == value
                                              for key, value in match.items())]
    rows = []
    for experiment in selected:
        values = _series_for(experiment, metric)
        if not values:
            continue
        stats = describe(values, "")
        rows.append(
            {
                "experiment_id": experiment.experiment_id,
                "backend": experiment.backend,
                "workload": experiment.workload,
                "pattern": experiment.pattern,
                "working_set_bytes": experiment.working_set_bytes,
                "stride_bytes": experiment.stride_bytes,
                "threads": experiment.threads,
                varying: getattr(experiment, varying),
                "metric": metric,
                **{k: stats[k] for k in ("n", "median", "mean", "stdev", "min", "max", "cv",
                                         "outliers_iqr")},
            }
        )
    if len(rows) < 2:
        reason = (f"needs at least 2 experiments differing in {varying} with metric "
                  f"'{metric}' and matching {match}; found {len(rows)}")
        return Comparison(name=name, status="insufficient", reason=reason)
    table = pd.DataFrame(rows).sort_values(varying).reset_index(drop=True)
    return Comparison(name=name, status="ok", table=table,
                      experiment_ids=sorted({r["experiment_id"] for r in rows}))


def ws_vs_throughput(experiments: Sequence[Experiment]) -> Comparison:
    return _sweep(experiments, name="working_set_vs_throughput", varying="working_set_bytes",
                  metric=THROUGHPUT, match={"kind": "memory"})


def ws_vs_latency(experiments: Sequence[Experiment]) -> Comparison:
    return _sweep(experiments, name="working_set_vs_latency", varying="working_set_bytes",
                  metric=LATENCY, match={"kind": "memory"})


def stride_vs_throughput(experiments: Sequence[Experiment]) -> Comparison:
    return _sweep(experiments, name="stride_vs_throughput", varying="stride_bytes",
                  metric=THROUGHPUT, match={"kind": "memory"})


def threads_vs_throughput(experiments: Sequence[Experiment]) -> Comparison:
    return _sweep(experiments, name="threads_vs_throughput", varying="threads",
                  metric=THROUGHPUT, match={"kind": "memory"})


def access_pattern_comparison(experiments: Sequence[Experiment]) -> Comparison:
    """Sequential vs strided vs random at the *same* working set and thread count."""
    by_size: dict[tuple[int, int], list[Experiment]] = {}
    for experiment in experiments:
        if experiment.kind != "memory":
            continue
        if experiment.workload not in {"sequential_read", "strided_read", "random_read"}:
            continue
        key = (experiment.working_set_bytes, experiment.threads)
        by_size.setdefault(key, []).append(experiment)

    rows = []
    for (size, threads), group in sorted(by_size.items()):
        patterns = {e.workload: e for e in group}
        if len(patterns) < 2:
            continue
        entry = {"working_set_bytes": size, "threads": threads}
        ids = []
        for workload, experiment in patterns.items():
            values = _series_for(experiment, THROUGHPUT)
            if not values:
                continue
            stats = describe(values, "")
            entry[f"{workload}_median_gbps"] = stats["median"]
            entry[f"{workload}_cv"] = stats["cv"]
            ids.append(experiment.experiment_id)
        if len([k for k in entry if k.endswith("_median_gbps")]) < 2:
            continue
        sequential = entry.get("sequential_read_median_gbps")
        random_read = entry.get("random_read_median_gbps")
        if sequential and random_read:
            entry["sequential_over_random"] = sequential / random_read
        entry["experiment_ids"] = ",".join(sorted(ids))
        rows.append(entry)

    if not rows:
        return Comparison(
            name="access_pattern_comparison", status="insufficient",
            reason="needs sequential_read, strided_read and/or random_read experiments at the "
                   "same working set and thread count; none matched",
        )
    return Comparison(name="access_pattern_comparison", status="ok",
                      table=pd.DataFrame(rows).sort_values(["working_set_bytes", "threads"]))


def contention_conditions(experiments: Sequence[Experiment]) -> Comparison:
    """cpu_only / gpu_only / concurrent, taken from contention runs only."""
    rows = []
    for experiment in experiments:
        contention = experiment.metadata.get("contention")
        if not contention:
            continue
        mode = str(contention.get("mode", ""))
        rows.append(
            {
                "scenario": contention.get("scenario", ""),
                "set_index": contention.get("set_index", 0),
                "mode": mode,
                "backend": experiment.backend,
                "experiment_id": experiment.experiment_id,
                "cpu_gbps": describe(_series_for(experiment, THROUGHPUT), "")["median"],
                "gpu_gbps": describe(_series_for(experiment, GPU_THROUGHPUT), "")["median"],
                "cpu_latency_ns": describe(_series_for(experiment, LATENCY), "")["median"],
            }
        )
    if not rows:
        return Comparison(name="contention_conditions", status="insufficient",
                          reason="no experiments carry a contention block "
                                 "(run 'uma-bench contention ...')")
    table = pd.DataFrame(rows)
    modes = set(table["mode"])
    if not {"cpu_only", "concurrent"} <= modes:
        return Comparison(
            name="contention_conditions", status="insufficient",
            reason="a contention comparison needs at least cpu_only and concurrent conditions; "
                   f"found {sorted(modes)}",
        )
    return Comparison(name="contention_conditions", status="ok", table=table)


def interference_table(experiments: Sequence[Experiment]) -> Comparison:
    """Slowdown / interference computed from the condition medians (not from the C++ report)."""
    conditions = contention_conditions(experiments)
    if not conditions.ok:
        return Comparison(name="interference", status="insufficient", reason=conditions.reason)

    table = conditions.table
    rows = []
    for (scenario, set_index), group in table.groupby(["scenario", "set_index"], sort=True):
        modes = {row["mode"]: row for _, row in group.iterrows()}
        if "concurrent" not in modes or "cpu_only" not in modes:
            continue
        cpu_base = modes["cpu_only"]["cpu_gbps"]
        cpu_conc = modes["concurrent"]["cpu_gbps"]
        gpu_base = modes.get("gpu_only", {}).get("gpu_gbps") if "gpu_only" in modes else None
        gpu_conc = modes["concurrent"]["gpu_gbps"]
        latency_base = modes["cpu_only"]["cpu_latency_ns"]
        latency_conc = modes["concurrent"]["cpu_latency_ns"]

        entry = {
            "scenario": scenario,
            "set_index": int(set_index),
            "cpu_baseline_gbps": cpu_base,
            "cpu_concurrent_gbps": cpu_conc,
            "cpu_slowdown": (cpu_base / cpu_conc) if cpu_conc else float("nan"),
            "gpu_baseline_gbps": gpu_base if gpu_base is not None else float("nan"),
            "gpu_concurrent_gbps": gpu_conc,
            "gpu_slowdown": (gpu_base / gpu_conc) if gpu_base and gpu_conc else float("nan"),
            "combined_effective_gbps": (cpu_conc + gpu_conc) if gpu_conc else float("nan"),
            "interference_ratio": (
                (cpu_conc + gpu_conc) / (cpu_base + gpu_base)
                if gpu_base and cpu_base and gpu_conc else float("nan")
            ),
            "cpu_latency_baseline_ns": latency_base,
            "cpu_latency_concurrent_ns": latency_conc,
            "cpu_latency_ratio": (
                latency_conc / latency_base if latency_base and latency_conc else float("nan")
            ),
            # A latency stream has no throughput, so "combined effective rate" and the
            # interference ratio are undefined for it. Recorded explicitly rather than
            # filled with a number that would mix a latency with a bandwidth.
            "stream_kind": ("latency" if latency_base and not cpu_base else "throughput"),
            # The combined number adds two *effective* rates that count different bytes
            # (CPU 8 B per element, GPU 4 B per node). It is a bookkeeping total, never a
            # hardware limit; the column makes that explicit in the CSV as well.
            "counted_bytes_note": (
                "combined = sum of per-stream effective rates (CPU counts 8 B/element, GPU "
                "counts 4 B/node); not a DRAM or hardware total"
            ),
            "experiment_ids": ",".join(sorted(group["experiment_id"])),
        }
        rows.append(entry)

    if not rows:
        return Comparison(name="interference", status="insufficient",
                          reason="no scenario contains both cpu_only and concurrent conditions")
    return Comparison(name="interference", status="ok", table=pd.DataFrame(rows))


def kv_comparison(experiments: Sequence[Experiment]) -> Comparison:
    rows = []
    for experiment in experiments:
        kv = experiment.kv
        if not kv:
            continue
        traffic = kv.get("traffic", {})
        frames = experiment.measured()
        useful = describe(_series_for(experiment, THROUGHPUT), "GB/s")
        total = describe(experiment.values("total_traffic_gbps"), "GB/s")
        latency = describe(experiment.values("latency_us_per_selection"), "us")
        error = describe(experiment.values("max_abs_error"), "")
        rows.append(
            {
                "experiment_id": experiment.experiment_id,
                "op": kv.get("op", ""),
                "dtype": kv.get("dtype", ""),
                "access": kv.get("access", ""),
                "threads": experiment.threads,
                "blocks": kv.get("geometry", {}).get("blocks", 0),
                "selected_blocks": kv.get("selection", {}).get("selected_blocks", 0),
                "pool_bytes": traffic and kv.get("geometry", {}).get("pool_bytes", 0),
                "useful_bytes": traffic.get("useful_bytes", 0),
                "total_traffic_bytes": traffic.get("total_traffic_bytes", 0),
                "useful_gbps": useful["median"],
                "useful_gbps_cv": useful["cv"],
                "total_gbps": total["median"],
                "latency_us": latency["median"],
                "max_abs_error": error["median"],
                "n": useful["n"],
                "validation": kv.get("validation", {}).get("result", ""),
                "frames": len(frames),
            }
        )
    if not rows:
        return Comparison(name="kv_comparison", status="insufficient",
                          reason="no experiments carry a kv block (run 'uma-bench kv ...')")
    return Comparison(name="kv_comparison", status="ok", table=pd.DataFrame(rows))


def backend_comparison(experiments: Sequence[Experiment]) -> Comparison:
    """CPU vs GPU vs concurrent, preferring contention conditions when present."""
    contention = contention_conditions(experiments)
    if contention.ok:
        table = contention.table.copy()
        table["source"] = "contention conditions"
        return Comparison(name="backend_comparison", status="ok", table=table,
                          experiment_ids=sorted(table["experiment_id"]))
    rows = []
    for experiment in experiments:
        if experiment.kind != "memory":
            continue
        values = _series_for(experiment, GPU_THROUGHPUT) or _series_for(experiment, THROUGHPUT)
        if not values:
            continue
        stats = describe(values, "GB/s")
        rows.append(
            {
                "experiment_id": experiment.experiment_id,
                "backend": experiment.backend,
                "workload": experiment.workload,
                "working_set_bytes": experiment.working_set_bytes,
                "median_gbps": stats["median"],
                "n": stats["n"],
                "source": "single-backend runs",
            }
        )
    # Only a *matched* configuration may be compared: same workload, same working set,
    # at least two backends. Comparing "best CPU number" with "best GPU number" from
    # different workloads/sizes is not a comparison, it is a coincidence.
    frame = pd.DataFrame(rows)
    matched = []
    for (workload, size), group in frame.groupby(["workload", "working_set_bytes"], sort=True):
        if group["backend"].nunique() < 2:
            continue
        for record in group.to_dict("records"):
            matched.append(record)
    if not matched:
        backends = sorted({r["backend"] for r in rows})
        return Comparison(
            name="backend_comparison", status="insufficient",
            reason="needs the same workload and working set measured on two backends (or "
                   f"contention conditions); found backends {backends or 'none'} but no matching "
                   "workload/size pair",
        )
    return Comparison(name="backend_comparison", status="ok", table=pd.DataFrame(matched))


def variability_table(experiments: Sequence[Experiment]) -> pd.DataFrame:
    """Per-repetition spread for every experiment/metric (raw values preserved)."""
    rows = []
    for experiment in experiments:
        frame = experiment.measured()
        if frame.empty:
            continue
        for (metric, unit), group in frame.groupby(["metric", "unit"], sort=True):
            values = [float(v) for v in group.sort_values("run_index")["value"]]
            stats = describe(values, str(unit))
            rows.append(
                {
                    "experiment_id": experiment.experiment_id,
                    "provenance": experiment.provenance,
                    "workload": experiment.workload,
                    "metric": metric,
                    "unit": unit,
                    "n": stats["n"],
                    "cv": stats["cv"],
                    "stdev": stats["stdev"],
                    "median": stats["median"],
                    "outliers_iqr": stats["outliers_iqr"],
                    "values": ";".join(f"{v:.17g}" for v in values),
                }
            )
    return pd.DataFrame(rows)


def all_comparisons(experiments: Sequence[Experiment]) -> list[Comparison]:
    return [
        ws_vs_throughput(experiments),
        ws_vs_latency(experiments),
        access_pattern_comparison(experiments),
        stride_vs_throughput(experiments),
        threads_vs_throughput(experiments),
        backend_comparison(experiments),
        interference_table(experiments),
        kv_comparison(experiments),
    ]
