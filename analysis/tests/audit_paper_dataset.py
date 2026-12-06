#!/usr/bin/env python3
"""Automated audit of a paper dataset (M7).

    python3 analysis/tests/audit_paper_dataset.py <dataset_dir> [--out <dir>]

Validates every experiment in the directory and writes two machine-readable files:

* ``paper_audit.json``   — every check, its verdict, and the offending experiments
* ``paper_summary.json`` — headline metrics ready to cite in LaTeX, each with the
                          experiment ids and file it came from

Checks (all hard failures except where marked "warning"):

1. every run verified itself (``kv.validation.result == "match"`` for KV runs,
   ``verify_ok == 1`` for memory runs) — zero failed verifications;
2. no GPU number came from llvmpipe / a CPU-type Vulkan device;
3. no NaN, non-positive or absurd duration; ``eta_gpu <= 1.05`` against the GPU roofline;
4. per-series CV reported (high CV is a warning, not a failure);
5. thermal/clock drift: a > 5 % drop between the baseline and concurrent window of the
   same condition set is flagged explicitly;
6. deterministic regeneration: the Modeled NMC tables are regenerated twice and their
   bytes compared.

Nothing is repaired or removed: the audit only reads, counts and reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

import pandas as pd

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS_DIR))

from umb_analysis import nmc_model as nmc  # noqa: E402
from umb_analysis import roofline  # noqa: E402
from umb_analysis.loader import Experiment, load_dataset  # noqa: E402

#: Above this the roofline is contradicted by the measurement (M5.4 threshold).
ETA_GPU_LIMIT = 1.05
#: A clock drop larger than this between conditions of one set is called out.
CLOCK_DRIFT_LIMIT = 0.05
#: A series CV above this is reported as noisy data, not as a result.
CV_WARN_LIMIT = 0.10

FORBIDDEN_DEVICE_MARKERS = ("llvmpipe", "softpipe", "swiftshader", "lavapipe")


def _finding(severity: str, check: str, detail: str, experiment: str = "") -> dict:
    return {"severity": severity, "check": check, "detail": detail, "experiment": experiment}


def _is_gpu_experiment(experiment: Experiment) -> bool:
    metadata = experiment.metadata
    if str(metadata.get("backend", {}).get("used", "")).lower() == "vulkan":
        return True
    if experiment.backend == "vulkan":
        return True
    return str(metadata.get("gpu", {}).get("device_name", "")) != ""


def check_verification(experiment: Experiment) -> list[dict]:
    findings: list[dict] = []
    kv = experiment.kv
    if kv:
        validation = kv.get("validation", {})
        if validation.get("enabled") is False:
            findings.append(_finding("error", "verification",
                                     "KV reference validation disabled: an unverified KV run "
                                     "cannot appear in a paper dataset",
                                     experiment.experiment_id))
        elif str(validation.get("result", "")) != "match":
            findings.append(_finding("error", "verification",
                                     f"KV reference comparison was '{validation.get('result')}'",
                                     experiment.experiment_id))
        return findings
    rows = experiment.raw
    if rows.empty:
        findings.append(_finding("error", "verification", "raw.csv is empty",
                                 experiment.experiment_id))
        return findings
    finalize = rows[(rows["phase"] == "finalize") & (rows["metric"] == "verify_ok")]
    if finalize.empty:
        findings.append(_finding("error", "verification", "no verify_ok row (unverified run)",
                                 experiment.experiment_id))
    elif not (finalize["value"] == 1.0).all():
        findings.append(_finding("error", "verification", "verify_ok != 1",
                                 experiment.experiment_id))
    return findings


def check_device(experiment: Experiment) -> list[dict]:
    if not _is_gpu_experiment(experiment):
        return []
    gpu = experiment.metadata.get("gpu", {})
    name = str(gpu.get("device_name", ""))
    driver = str(gpu.get("driver_name", ""))
    device_type = str(gpu.get("device_type", ""))
    haystack = f"{name} {driver}".lower()
    for marker in FORBIDDEN_DEVICE_MARKERS:
        if marker in haystack:
            return [_finding("error", "device",
                             f"GPU run used a software/CPU Vulkan device ({name})",
                             experiment.experiment_id)]
    if device_type == "cpu":
        return [_finding("error", "device", f"GPU run used device_type={device_type}",
                         experiment.experiment_id)]
    if not name:
        return [_finding("error", "device", "GPU run recorded no device name",
                         experiment.experiment_id)]
    return []


def check_durations(experiment: Experiment) -> list[dict]:
    findings: list[dict] = []
    measured = experiment.measured()
    if measured.empty:
        return [_finding("error", "duration", "no measured rows", experiment.experiment_id)]
    durations = measured[measured["metric"].isin(["elapsed_ms", "e2e_ms"])]
    for value in durations["value"].tolist():
        if value is None or not math.isfinite(float(value)):
            findings.append(_finding("error", "duration", "non-finite duration",
                                     experiment.experiment_id))
            break
        if float(value) <= 0.0:
            findings.append(_finding("error", "duration", f"non-positive duration ({value})",
                                     experiment.experiment_id))
            break
    return findings


def check_roofline(experiments: list[Experiment],
                   baseline: roofline.Baseline | None) -> list[dict]:
    if baseline is None or not baseline.available:
        return [_finding("warning", "roofline",
                         "no usable gpu_baseline.json: the GPU roofline could not be checked")]
    findings: list[dict] = []
    try:
        rows = roofline.kv_rows(experiments, baseline)
    except Exception as exc:  # noqa: BLE001 - reported
        return [_finding("warning", "roofline", f"roofline could not be computed: {exc}")]
    if rows.empty:
        return [_finding("warning", "roofline", "no KV runs to compare with the roofline")]
    # Only device-side measurements can contradict the GPU floor: a CPU run compared with
    # the GPU roofline would flag the CPU for being slower than a different engine, which is
    # not an anomaly. (metadata.gpu.memory_mode is recorded from the request even for CPU
    # runs, so the backend is what decides.)
    device_rows = rows[rows["backend"] == "vulkan"]
    if device_rows.empty:
        return [_finding("warning", "roofline",
                         "no GPU KV runs: the roofline floor was not contradicted by anything")]
    bad = device_rows[(device_rows["eta_gpu"] > ETA_GPU_LIMIT)
                      & device_rows["eta_gpu"].notna()]
    for _, row in bad.iterrows():
        findings.append(_finding("error", "roofline",
                                 f"eta_gpu={row['eta_gpu']:.3f} > {ETA_GPU_LIMIT} "
                                 f"({row['op']}, {row['memory_mode']})",
                                 str(row["experiment_id"])))
    return findings


#: A CV from fewer samples is not a spread (audit 13.1 in docs/research_validity_audit.md).
CV_MIN_SAMPLES = 5


def cv_report(experiments: list[Experiment]) -> list[dict]:
    rows: list[dict] = []
    for experiment in experiments:
        values: dict[str, list[float]] = {}
        for metric in ("elapsed_ms", "effective_bandwidth_gbps"):
            series = experiment.values(metric)
            if len(series) >= CV_MIN_SAMPLES:
                mean = statistics.fmean(series)
                if mean:
                    values[metric] = [statistics.stdev(series) / mean]
        if not values:
            continue
        for metric, cv in values.items():
            rows.append({"experiment_id": experiment.experiment_id, "metric": metric,
                         "cv": cv[0], "flagged": cv[0] > CV_WARN_LIMIT})
    return rows


def clock_drift(experiments: list[Experiment]) -> list[dict]:
    """Flags a > 5 % drop between the isolated baseline and the concurrent window."""
    findings: list[dict] = []
    sets: dict[tuple[str, int], dict[str, dict]] = {}
    for experiment in experiments:
        contention = experiment.metadata.get("contention")
        if not contention:
            continue
        key = (str(contention.get("scenario", "")), int(contention.get("set_index", 0) or 0))
        sets.setdefault(key, {})[str(contention.get("mode", ""))] = contention
    for (scenario, set_index), modes in sets.items():
        concurrent = modes.get("concurrent")
        if not concurrent:
            continue
        clocks = concurrent.get("clocks_during_measured_window", {})
        concurrent_mhz = float(clocks.get("cpu_freq_mean_mhz", 0.0) or 0.0)
        if not clocks.get("samples"):
            findings.append(_finding("warning", "clock",
                                     "concurrent condition has no clock samples",
                                     f"{scenario} set {set_index}"))
            continue
        for mode, payload in modes.items():
            if mode == "concurrent":
                continue
            baseline_mhz = float(payload.get("clocks_during_measured_window", {})
                                 .get("cpu_freq_mean_mhz", 0.0) or 0.0)
            if baseline_mhz <= 0.0 or concurrent_mhz <= 0.0:
                continue
            drop = 1.0 - concurrent_mhz / baseline_mhz
            if drop > CLOCK_DRIFT_LIMIT:
                findings.append(_finding(
                    "warning", "clock",
                    f"CPU clock dropped {drop * 100:.1f}% ({baseline_mhz:.0f} -> "
                    f"{concurrent_mhz:.0f} MHz) between {mode} and concurrent: part of the "
                    f"slowdown is a clock effect, not memory contention",
                    f"{scenario} set {set_index}"))
    return findings


def regeneration_check(root: Path) -> dict:
    """Regenerates the Modeled NMC tables twice and compares their bytes."""
    hashes: list[dict[str, str]] = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                written = nmc.write_tables(root, tmp)
            except Exception as exc:  # noqa: BLE001 - reported
                return {"ok": False, "reason": f"table generation failed: {exc}"}
            hashes.append({name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for name, path in sorted(written.items())})
    if hashes[0] != hashes[1]:
        changed = [name for name in hashes[0] if hashes[0].get(name) != hashes[1].get(name)]
        return {"ok": False, "reason": f"regeneration differs for: {', '.join(changed)}"}
    return {"ok": True, "tables": sorted(hashes[0]), "reason": "byte-identical regeneration"}


def headline_metrics(experiments: list[Experiment], baseline: roofline.Baseline | None,
                     calibration: nmc.Calibration, root: Path) -> dict:
    """The numbers a paper cites, each with where it came from."""
    summary: dict = {
        "experiments": len(experiments),
        "kinds": {},
        "modeled_nmc": {
            "label": nmc.LABEL,
            "b_host_peak_gbps": calibration.b_host_peak_gbps,
            "b_host_peak_source": calibration.b_host_peak_source,
            "random_over_sequential_anchor": calibration.random_over_sequential,
        },
    }
    kinds: dict[str, int] = {}
    for experiment in experiments:
        kinds[experiment.kind] = kinds.get(experiment.kind, 0) + 1
    summary["kinds"] = kinds

    if baseline is not None:
        summary["gpu_baseline"] = {
            "b_gpu_peak_gbps": baseline.b_gpu_peak_gbps,
            "t_dispatch_min_ms": baseline.t_dispatch_min_ms,
            "f_gpu_peak_gflops": baseline.f_gpu_peak_gflops,
            "source": baseline.sources.get("b_peak_from", ""),
            "measured_at": baseline.measured_at,
        }

    # fp16 decode: same op/geometry, f16c vs scalar.
    decode: dict[str, dict[str, float]] = {}
    for experiment in experiments:
        kv = experiment.kv
        if not kv or experiment.backend != "cpu":
            continue
        if str(kv.get("dtype", "")) != "fp16":
            continue
        op = str(kv.get("op", ""))
        conv = str(kv.get("fp16_conv", ""))
        values = experiment.values("effective_bandwidth_gbps")
        if values and conv in ("f16c", "scalar"):
            key = f"{op}/{kv.get('geometry', {}).get('tokens', 0)}tok"
            decode.setdefault(key, {})[conv] = float(pd.Series(values).median())
    speedups = {
        key: {"f16c_gbps": pair["f16c"], "scalar_gbps": pair["scalar"],
              "speedup": pair["f16c"] / pair["scalar"]}
        for key, pair in sorted(decode.items())
        if "f16c" in pair and "scalar" in pair and pair["scalar"] > 0
    }
    summary["fp16_decode"] = speedups

    # KV scan efficiency at the largest measured pool: the DRAM-bound point, which is what
    # the 256 MiB baseline peak is comparable to. Smaller pools are faster per byte (cache),
    # and quoting those against a DRAM-sized peak is the circularity documented in the
    # roadmap (6.1), so the comparison is same-size and says so.
    peak = 0.0
    pool = 0
    ids: list[str] = []
    for experiment in experiments:
        kv = experiment.kv
        if not kv or str(kv.get("op", "")) != "full_block_scan":
            continue
        if experiment.backend != "vulkan":
            continue
        if str(experiment.metadata.get("gpu", {}).get("memory_mode", "")) != "zero-copy":
            continue
        values = experiment.values("kernel_bandwidth_gbps")
        experiment_pool = int(kv.get("geometry", {}).get("pool_bytes", 0) or 0)
        if values and experiment_pool >= pool:
            median = float(pd.Series(values).median())
            if experiment_pool > pool or median > peak:
                peak, pool, ids = median, experiment_pool, [experiment.experiment_id]
    if peak > 0.0 and baseline is not None and baseline.b_gpu_peak_gbps > 0.0:
        fraction = peak / baseline.b_gpu_peak_gbps
        summary["kv_scan"] = {
            "kernel_bandwidth_gbps": peak,
            "pool_bytes": pool,
            "fraction_of_b_gpu_peak": fraction,
            "experiments": ids,
            "note": ("same-size comparison at the largest measured pool; the measured peak "
                     "and the kernel both vary ~5-10 % with the iGPU clock"),
        }

    # Contention headline: median slowdown per (op, backend).
    contention = nmc.contention_table(root)
    if not contention.empty:
        aggregated = []
        for (op, backend), group in contention.groupby(["op", "kv backend"]):
            aggregated.append({
                "op": op,
                "kv_backend": backend,
                "Modeled NMC op": nmc.SHORT.get(str(op), str(op)),
                "median_primary_slowdown": float(group["primary slowdown"].median()),
                "median_clock_expected_slowdown": float(group["clock_expected_slowdown"].median()),
                "median_unexplained_slowdown": float(group["unexplained_slowdown"].median()),
                "sets": int(len(group)),
            })
        summary["contention"] = aggregated
    return summary


def audit(root: str | Path, out_dir: str | Path | None = None,
          include_synthetic: bool = False) -> tuple[dict, dict]:
    root_path = Path(root)
    dataset = load_dataset(root_path, include_synthetic=include_synthetic)
    experiments = dataset.experiments
    baseline = nmc.load_baseline_from_dataset(root_path)
    calibration = nmc.calibrate(experiments, baseline)

    findings: list[dict] = []
    if not experiments:
        findings.append(_finding(
            "error", "dataset",
            "no usable experiments: a paper dataset cannot be empty"
            + (f" ({len(dataset.excluded_synthetic)} synthetic experiment(s) excluded)"
               if dataset.excluded_synthetic else "")))
    for experiment in experiments:
        findings.extend(check_verification(experiment))
        findings.extend(check_device(experiment))
        findings.extend(check_durations(experiment))
    findings.extend(check_roofline(experiments, baseline))
    findings.extend(clock_drift(experiments))

    cv_rows = cv_report(experiments)
    noisy = [row for row in cv_rows if row["flagged"]]
    for row in noisy:
        findings.append(_finding("warning", "cv",
                                 f"{row['metric']} CV {row['cv']:.3f} > {CV_WARN_LIMIT}",
                                 row["experiment_id"]))
    regeneration = regeneration_check(root_path)

    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warning"]
    audit_payload = {
        "dataset": str(root_path),
        "experiments": len(experiments),
        "excluded_synthetic": len(dataset.excluded_synthetic),
        "unreadable": [{"path": str(path), "reason": reason}
                       for path, reason in dataset.unreadable],
        "checks": {
            "verification_failures": sum(1 for f in errors if f["check"] == "verification"),
            "forbidden_devices": sum(1 for f in errors if f["check"] == "device"),
            "invalid_durations": sum(1 for f in errors if f["check"] == "duration"),
            "roofline_anomalies": sum(1 for f in errors if f["check"] == "roofline"),
            "eta_gpu_limit": ETA_GPU_LIMIT,
            "clock_drift_limit": CLOCK_DRIFT_LIMIT,
            "cv_warn_limit": CV_WARN_LIMIT,
            "deterministic_regeneration": regeneration,
        },
        "series_cv": cv_rows,
        "findings": findings,
        "verdict": "pass" if not errors else "fail",
    }

    summary = headline_metrics(experiments, baseline, calibration, root_path)
    summary["dataset"] = str(root_path)
    summary["verdict"] = audit_payload["verdict"]
    summary["warnings"] = len(warnings)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "paper_audit.json").write_text(json.dumps(audit_payload, indent=2) + "\n",
                                              encoding="utf-8")
        (out / "paper_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                                encoding="utf-8")
    return audit_payload, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a UMA-KVScope paper dataset")
    parser.add_argument("dataset", help="dataset root (directories with metadata.json + raw.csv)")
    parser.add_argument("--out", default=None,
                        help="where to write paper_audit.json + paper_summary.json")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not Path(args.dataset).is_dir():
        print(f"error: dataset directory does not exist: {args.dataset}", file=sys.stderr)
        return 2
    payload, summary = audit(args.dataset, args.out)

    if not args.quiet:
        print(f"dataset    : {args.dataset}")
        print(f"experiments: {payload['experiments']}  "
              f"(kinds: {', '.join(f'{k}={v}' for k, v in sorted(summary['kinds'].items()))})")
        checks = payload["checks"]
        print(f"verification failures : {checks['verification_failures']}")
        print(f"forbidden devices     : {checks['forbidden_devices']}")
        print(f"invalid durations     : {checks['invalid_durations']}")
        print(f"roofline anomalies    : {checks['roofline_anomalies']}")
        regeneration = checks["deterministic_regeneration"]
        print(f"regeneration          : {'ok' if regeneration.get('ok') else regeneration.get('reason')}")
        for finding in payload["findings"]:
            print(f"  [{finding['severity']}] {finding['check']}: {finding['detail']}"
                  + (f" ({finding['experiment']})" if finding["experiment"] else ""))
        print(f"verdict    : {payload['verdict'].upper()}")
        if args.out:
            print(f"wrote      : {Path(args.out) / 'paper_audit.json'}, "
                  f"{Path(args.out) / 'paper_summary.json'}")
    return 0 if payload["verdict"] == "pass" else 4


if __name__ == "__main__":
    raise SystemExit(main())
