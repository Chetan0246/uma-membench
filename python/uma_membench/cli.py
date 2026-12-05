"""Command line entry point: python -m uma_membench <command> ..."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from . import stats
from .io import Experiment, load_all


#: Metrics that are setup/verification bookkeeping rather than measurements.
BOOKKEEPING_METRICS = frozenset(
    {"alloc_ms", "init_ms", "bytes_allocated", "verify_ms", "verify_ok",
     "verify_elements_checked"}
)


def _fmt(value: float, unit: str) -> str:
    if unit == "B":
        return f"{value / (1024 * 1024):.2f} MiB"
    if unit == "count":
        return f"{value:.0f}"
    return f"{value:.4g} {unit}"


def _print_experiment(experiment: Experiment, metric: str | None = None) -> None:
    meta = experiment.metadata
    print(f"{experiment.id}")
    print(
        f"  backend={experiment.backend} workload={experiment.workload}"
        f"/{experiment.pattern} size={experiment.working_set_bytes / (1024*1024):.2f} MiB"
        f" stride={experiment.stride_bytes} B threads={experiment.threads}"
        f" reps={meta['workload']['measured_repetitions']}"
        f" warmup={meta['workload']['warmup_repetitions']}"
    )
    available = [m for m in experiment.metrics if m not in BOOKKEEPING_METRICS]
    metrics = [metric] if metric else available
    for name in metrics:
        values = experiment.values(name)
        if not values:
            continue
        unit = ""
        for row in experiment.raw:
            if row["metric"] == name:
                unit = row["unit"]
                break
        summary = stats.summarize(values)
        lo, hi = stats.bootstrap_ci(values)
        print(
            f"  {name:<28} n={summary['n']:<3} mean={_fmt(summary['mean'], unit):>14}"
            f"  median={_fmt(summary['median'], unit):>14}"
            f"  cv={summary['cv']:.3f}  95% CI mean=[{_fmt(lo, unit)}, {_fmt(hi, unit)}]"
        )


def cmd_summary(args: argparse.Namespace) -> int:
    experiments = load_all(args.results)
    if not experiments:
        print(f"no complete experiments under {args.results}", file=sys.stderr)
        return 1
    for experiment in experiments:
        _print_experiment(experiment, args.metric)
        print()
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    for experiment in load_all(args.results):
        meta = experiment.metadata["experiment"]
        print(f"{meta['id']}\t{meta['started_utc']}\t{experiment.backend}\t{experiment.workload}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Recompute the C++ summary statistics from raw.csv and compare.

    This is the reproducibility self-check: if the two implementations disagree,
    either the schema drifted or one of them has a bug.
    """
    experiments = load_all(args.results)
    if not experiments:
        print(f"no complete experiments under {args.results}", file=sys.stderr)
        return 1

    failures = 0
    for experiment in experiments:
        for row in experiment.summary:
            metric = row["metric"]
            scope = row["scope"]
            thread_id = -1 if scope == "aggregate" else int(row["thread_id"])
            # Schema >= 1.2 summaries are per backend; older files have no such column.
            backend = row.get("backend")
            values = experiment.values(metric, thread_id=thread_id, backend=backend)
            if not values:
                print(f"  MISSING raw rows for {experiment.id} {metric} ({scope})")
                failures += 1
                continue
            recomputed = stats.summarize(values)
            # Tolerance rule: relative to the metric's own scale (its mean/median), not to
            # the field being compared. A stdev of ~1e-19 for a metric whose mean is
            # ~2e-3 is floating-point noise from summing in a different order, not a
            # disagreement; comparing it relatively to itself would flag it forever.
            field_scale = max(abs(float(row["mean"])), abs(float(row["median"])), 1e-30)
            for field in ("n", "mean", "median", "stdev", "min", "max", "p05", "p95", "p99", "cv"):
                expected = row[field]
                actual = recomputed[field]
                if field == "n":
                    ok = int(expected) == int(actual)
                else:
                    tolerance = max(1e-9 * abs(float(expected)), 1e-12 * field_scale)
                    ok = abs(float(expected) - float(actual)) <= tolerance
                if not ok:
                    print(
                        f"  MISMATCH {experiment.id} {metric} ({scope}) {field}: "
                        f"summary.csv={expected} recomputed={actual}"
                    )
                    failures += 1
        # Every summary row must describe the same metric set as the raw table.
        raw_metrics = set(experiment.metrics)
        summary_metrics = {row["metric"] for row in experiment.summary}
        if summary_metrics - raw_metrics:
            print(f"  MISMATCH {experiment.id}: summary metrics not present in raw.csv")
            failures += 1

    total = len(experiments)
    if failures:
        print(f"\nverify: {failures} problem(s) across {total} experiment(s)")
        return 1
    print(f"verify: {total} experiment(s) consistent (raw.csv -> summary.csv)")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    from . import plots  # imported here: matplotlib is optional

    experiments = load_all(args.results)
    if not experiments:
        print(f"no complete experiments under {args.results}", file=sys.stderr)
        return 1
    if args.kind == "sweep":
        path = plots.plot_metric_vs_working_set(experiments, args.metric, args.out)
    elif args.kind == "spread":
        path = plots.plot_repetition_spread(experiments, args.metric, args.out)
    else:
        path = plots.plot_backend_comparison(experiments, args.metric, args.out)
    print(path)
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    experiment = load_all(args.results)
    for item in experiment:
        if item.id == args.experiment_id:
            print(json.dumps(item.metadata, indent=2, sort_keys=True))
            return 0
    print(f"experiment not found: {args.experiment_id}", file=sys.stderr)
    return 1


def cmd_contention_summary(args: argparse.Namespace) -> int:
    from . import contention as con

    report = con.load_report(args.results)
    estimates = con.ratio_estimates(report, robust=args.robust)
    if not estimates:
        print("no concurrent condition in this report", file=sys.stderr)
        return 1

    latency = con.is_latency(report)
    print(f"scenario: {report.get('scenario', {}).get('label')}")
    print(f"sets    : {len(estimates)}   outlier rule: "
          f"{con.IQR_RULE if args.robust else 'none'}")
    print(f"cpu metric: {con.primary_metric_for(report, 'cpu')}   "
          f"gpu metric: {con.primary_metric_for(report, 'gpu')}")
    print()
    header = (f"{'set':>3} {'cpu_alone':>10} {'cpu_conc':>9} {'cpu_slow':>9} "
              f"{'95% CI':>16} {'gpu_alone':>10} {'gpu_conc':>9} {'gpu_slow':>9} "
              f"{'interf':>7} {'clock':>6} {'unexpl':>6}")
    print(header)
    for e in estimates:
        a, b = e.cpu_slowdown_ci
        ci = "n/a" if math.isnan(a) else f"{a:.2f}-{b:.2f}"
        print(f"{e.set_index:>3} {e.cpu_baseline:>10.4g} {e.cpu_concurrent:>9.4g} "
              f"{e.cpu_slowdown:>9.3f} {ci:>16} {e.gpu_baseline:>10.4g} "
              f"{e.gpu_concurrent:>9.4g} {e.gpu_slowdown:>9.3f} {e.interference_ratio:>7.3f} "
              f"{e.cpu_clock_ratio:>6.3f} {e.cpu_unexplained_slowdown:>6.3f}")

    aggregate = con.across_sets(estimates)
    print()
    for field in ("cpu_slowdown", "gpu_slowdown", "interference_ratio",
                  "cpu_unexplained_slowdown"):
        summary = aggregate.get(field, {})
        if summary.get("n", 0) >= 1:
            print(f"across sets: {field:<26} median={summary['median']:.3f} "
                  f"mean={summary['mean']:.3f} sd={summary['stdev']:.3f} n={summary['n']}")
    if latency:
        print("\ncpu metric is latency: slowdown > 1 means slower (not less bandwidth)")

    out_csv = args.out_csv or (Path(args.results) / "contention-ratios-analysis.csv")
    con.write_ratio_csv(estimates, out_csv, robust=args.robust)
    out_json = args.out_json or (Path(args.results) / "contention-analysis.json")
    con.write_report_json(report, estimates, out_json, robust=args.robust)
    print(f"\nwrote {out_csv}")
    print(f"wrote {out_json}")
    print("\nassociation only: no PMU counters were available, so no resource is named as a cause")
    return 0


def cmd_contention_plot(args: argparse.Namespace) -> int:
    from . import contention as con

    report = con.load_report(args.results)
    if args.kind == "conditions":
        path = con.plot_conditions(report, args.out)
    else:
        path = con.plot_ratios(report, args.out, robust=args.robust)
    print(path)
    return 0


def cmd_contention_matrix(args: argparse.Namespace) -> int:
    from . import contention as con

    scenarios = con.load_scenarios(args.root)
    if not scenarios:
        print(f"no contention.json under {args.root}", file=sys.stderr)
        return 1
    out_csv = args.out_csv or (Path(args.root) / "contention-matrix.csv")
    con.write_scenario_matrix(scenarios, out_csv, robust=args.robust)
    print(f"{'scenario':<40} {'cpu_wl':<15} {'gpu_wl':<14} {'thr':>3} {'cpu_slow':>9} {'clock':>6} {'unexpl':>7} {'interf':>7}")
    for report in scenarios:
        row = con.scenario_rows(report, robust=args.robust)
        print(f"{row.scenario:<40} {row.cpu_workload:<15} {row.gpu_workload:<14} "
              f"{row.cpu_threads:>3} {row.cpu_slowdown:>9.3f} {row.cpu_clock_ratio:>6.3f} "
              f"{row.cpu_unexplained_slowdown:>7.3f} {row.interference_ratio:>7.3f}")
    print(f"\nwrote {out_csv}  (outlier rule: {con.IQR_RULE if args.robust else 'none'})")
    if args.out_png:
        path = con.plot_scenario_matrix(scenarios, args.out_png)
        print(f"wrote {path}")
    return 0


def cmd_kv_summary(args: argparse.Namespace) -> int:
    from . import kv as kvmod

    experiments = kvmod.load_kv(args.results)
    rows = kvmod.rows(experiments)
    print(kvmod.format_table(rows))
    out_csv = args.out_csv or (Path(args.results) / "kv-summary.csv")
    kvmod.write_summary_csv(rows, out_csv)
    print(f"\nwrote {out_csv}")

    ops = sorted({r.op for r in rows})
    bad = [r for r in rows if r.validation != "match"]
    print(f"operations: {', '.join(ops)}")
    print(f"validation: {len(rows) - len(bad)}/{len(rows)} runs matched their reference"
          + ("" if not bad else f" — MISMATCH in {[r.experiment_id for r in bad]}"))
    quant = [r for r in rows if not math.isnan(r.max_abs_error)]
    for r in quant:
        print(f"quant {r.dtype}: max|err|={r.max_abs_error:.6g} mean|err|={r.mean_abs_error:.6g}")
    return 0 if not bad else 2


def cmd_kv_plot(args: argparse.Namespace) -> int:
    from . import kv as kvmod

    rows = kvmod.rows(kvmod.load_kv(args.results))
    if args.kind == "ops":
        path = kvmod.plot_operations(rows, args.out)
    elif args.kind == "patterns":
        path = kvmod.plot_access_patterns(rows, args.out)
    else:
        path = kvmod.plot_thread_scaling(rows, args.out)
    print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m uma_membench",
        description="Analyse UMA-MemBench results (JSON metadata + CSV measurements).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_summary = sub.add_parser("summary", help="print summary statistics per experiment")
    p_summary.add_argument("results", type=Path)
    p_summary.add_argument("--metric", help="only this metric")
    p_summary.set_defaults(func=cmd_summary)

    p_list = sub.add_parser("list", help="list experiment ids")
    p_list.add_argument("results", type=Path)
    p_list.set_defaults(func=cmd_list)

    p_verify = sub.add_parser("verify", help="cross-check summary.csv against raw.csv")
    p_verify.add_argument("results", type=Path)
    p_verify.set_defaults(func=cmd_verify)

    p_plot = sub.add_parser("plot", help="write a figure (needs matplotlib)")
    p_plot.add_argument("results", type=Path)
    p_plot.add_argument("--metric", default="effective_bandwidth_gbps")
    p_plot.add_argument("--kind", choices=["sweep", "spread", "backend"], default="sweep")
    p_plot.add_argument("--out", type=Path, default=Path("plot.png"))
    p_plot.set_defaults(func=cmd_plot)

    p_con = sub.add_parser("contention-summary",
                           help="ratio table for a contention report (baselines vs concurrent)")
    p_con.add_argument("results", type=Path)
    p_con.add_argument("--robust", action="store_true",
                       help="exclude IQR outliers from this derived table only (raw data untouched)")
    p_con.add_argument("--out-csv", type=Path)
    p_con.add_argument("--out-json", type=Path)
    p_con.set_defaults(func=cmd_contention_summary)

    p_cplot = sub.add_parser("contention-plot", help="plot a contention report")
    p_cplot.add_argument("results", type=Path)
    p_cplot.add_argument("--kind", choices=["conditions", "ratios"], default="conditions")
    p_cplot.add_argument("--out", type=Path, default=Path("contention.png"))
    p_cplot.add_argument("--robust", action="store_true")
    p_cplot.set_defaults(func=cmd_contention_plot)

    p_matrix = sub.add_parser("contention-matrix",
                              help="aggregate several contention scenarios into one table")
    p_matrix.add_argument("root", type=Path)
    p_matrix.add_argument("--robust", action="store_true")
    p_matrix.add_argument("--out-csv", type=Path)
    p_matrix.add_argument("--out-png", type=Path)
    p_matrix.set_defaults(func=cmd_contention_matrix)

    p_kv = sub.add_parser("kv-summary", help="table + CSV for KV experiments")
    p_kv.add_argument("results", type=Path)
    p_kv.add_argument("--out-csv", type=Path)
    p_kv.set_defaults(func=cmd_kv_summary)

    p_kvplot = sub.add_parser("kv-plot", help="plots for KV experiments")
    p_kvplot.add_argument("results", type=Path)
    p_kvplot.add_argument("--kind", choices=["ops", "patterns", "threads"], default="ops")
    p_kvplot.add_argument("--out", type=Path, default=Path("kv.png"))
    p_kvplot.set_defaults(func=cmd_kv_plot)

    p_show = sub.add_parser("show", help="dump one experiment's metadata.json")
    p_show.add_argument("results", type=Path)
    p_show.add_argument("experiment_id")
    p_show.set_defaults(func=cmd_show)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
