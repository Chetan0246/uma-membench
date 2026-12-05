#!/usr/bin/env python3
"""UMA-MemBench analysis pipeline.

    python3 analysis/analyze.py --input results/ --output reports/

Reads every experiment directory under ``--input`` (metadata.json + raw.csv), recomputes
statistics from the raw measured rows, and writes CSV tables, PNG figures, a Markdown
report and a machine-readable JSON summary into ``--output``.

Design rules enforced by ``umb_analysis``:
  * statistics come from ``phase=measured`` aggregate rows; setup/verification excluded;
  * outliers are counted, never removed;
  * experiments are grouped by a provenance key (hardware + software configuration) and
    never aggregated across groups;
  * every analysis is either produced or reported as "insufficient data" with a reason;
  * synthetic datasets are excluded unless ``--include-synthetic`` is given, and are
    labelled everywhere they appear.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import platform
import sys
from pathlib import Path

import matplotlib
import numpy
import pandas

sys.path.insert(0, str(Path(__file__).resolve().parent))

from umb_analysis import __version__ as pipeline_version  # noqa: E402
from umb_analysis import figures as figures_mod  # noqa: E402
from umb_analysis import report as report_mod  # noqa: E402
from umb_analysis import summary as summary_mod  # noqa: E402
from umb_analysis.loader import load_dataset  # noqa: E402


def _versions() -> dict:
    return {
        "pipeline": pipeline_version,
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
        "matplotlib": matplotlib.__version__,
        "python": platform.python_version(),
    }


def _write_csv(frame, path: Path) -> Path | None:
    if frame is None or frame.empty:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="UMA-MemBench research analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 analysis/analyze.py --input results/ --output reports/\n"
            "  python3 analysis/analyze.py --input samples/ --output reports/ --dpi 150\n"
            "  python3 analysis/analyze.py --input analysis/tests/data/SYNTHETIC_DEMO \\\n"
            "      --output /tmp/synthetic-report --include-synthetic\n"
        ),
    )
    parser.add_argument("--input", default="results", help="results root (default: results)")
    parser.add_argument("--output", default="reports", help="report root (default: reports)")
    parser.add_argument("--include-synthetic", action="store_true",
                        help="include experiments marked synthetic (always banner-flagged)")
    parser.add_argument("--dpi", type=int, default=150, help="figure resolution (default 150)")
    parser.add_argument("--no-figures", action="store_true", help="tables and report only")
    parser.add_argument("--max-table-rows", type=int, default=25,
                        help="rows per table inside the Markdown report (CSVs keep everything)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)

    try:
        dataset = load_dataset(input_path, include_synthetic=args.include_synthetic)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: pass --input <results-dir>; every experiment directory needs "
              "metadata.json and raw.csv", file=sys.stderr)
        return 2

    if not dataset.experiments:
        print(f"error: no usable experiments under {input_path}", file=sys.stderr)
        if dataset.excluded_synthetic:
            print(f"hint: {len(dataset.excluded_synthetic)} synthetic experiment(s) were excluded; "
                  "pass --include-synthetic to include them (they will be labelled)", file=sys.stderr)
        if dataset.unreadable:
            for path, reason in dataset.unreadable[:5]:
                print(f"  unreadable: {path}: {reason}", file=sys.stderr)
        return 3

    output_path.mkdir(parents=True, exist_ok=True)
    figure_dir = output_path / "figures"
    generated_at = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    versions = _versions()

    # ---- tables ---------------------------------------------------------
    metrics = summary_mod.metrics_table(dataset.experiments)
    inventory = summary_mod.inventory_table(dataset.experiments)
    variability = summary_mod.variability_table(dataset.experiments)

    written: list[str] = []

    def note(path: Path | None) -> None:
        if path is not None:
            written.append(str(path))

    note(_write_csv(metrics, output_path / "metrics_summary.csv"))
    note(_write_csv(inventory, output_path / "inventory.csv"))
    note(_write_csv(variability, output_path / "variability.csv"))

    # ---- per-provenance analyses ---------------------------------------
    comparisons_by_group: dict[str, list] = {}
    figures_by_group: dict[str, list] = {}
    for group_key, experiments in sorted(dataset.by_provenance().items()):
        comparisons = summary_mod.all_comparisons(experiments)
        comparisons_by_group[group_key] = comparisons

        suffix = f"--{group_key}" if len(dataset.by_provenance()) > 1 else ""
        for comparison in comparisons:
            if comparison.ok:
                note(_write_csv(comparison.table,
                                output_path / f"comparison_{comparison.name}{suffix}.csv"))

        group_figures: list = []
        if not args.no_figures:
            comparison_map = {c.name: c for c in comparisons}
            group_figures = []
            for name, builder in [
                ("working_set_vs_throughput", figures_mod.ws_vs_throughput),
                ("working_set_vs_latency", figures_mod.ws_vs_latency),
                ("access_pattern_comparison", figures_mod.access_patterns),
                ("stride_vs_throughput", figures_mod.stride_vs_throughput),
                ("threads_vs_throughput", figures_mod.threads_vs_throughput),
                ("backend_comparison", figures_mod.backend_comparison),
                ("interference", figures_mod.interference),
                ("kv_comparison", figures_mod.kv_operations),
            ]:
                comparison = comparison_map.get(name)
                if comparison is None:
                    continue
                try:
                    result = builder(comparison, figure_dir, args.dpi)
                except Exception as exc:  # noqa: BLE001
                    result = figures_mod.FigureResult(
                        key=name, title=name, status="skipped",
                        reason=f"figure failed: {exc}")
                if result.ok and suffix:
                    renamed = result.path.with_name(result.path.stem + suffix + ".png")
                    result.path.rename(renamed)
                    result.path = renamed
                group_figures.append(result)

            variability_result = figures_mod.variability(experiments, figure_dir, args.dpi)
            if variability_result.ok and suffix:
                renamed = variability_result.path.with_name(
                    variability_result.path.stem + suffix + ".png")
                variability_result.path.rename(renamed)
                variability_result.path = renamed
            group_figures.append(variability_result)

        coverage = figures_mod.coverage_matrix(comparisons, experiments, figure_dir, args.dpi)
        group_figures.append(coverage)
        figures_by_group[group_key] = group_figures

    # ---- report + json --------------------------------------------------
    markdown = report_mod.build_markdown(
        dataset, comparisons_by_group, figures_by_group, metrics, inventory,
        input_path=str(input_path), output_path=str(output_path),
        generated_at=generated_at, versions=versions, max_rows=args.max_table_rows)
    report_path = output_path / "report.md"
    report_path.write_text(markdown, encoding="utf-8")

    # figure index: which figure used which experiments
    index_rows = [
        {"group": group, "figure": result.key, "title": result.title,
         "status": result.status, "path": str(result.path.relative_to(output_path))
         if result.path else "", "reason": result.reason,
         "experiments": ",".join(result.experiment_ids)}
        for group, results in sorted(figures_by_group.items())
        for result in results
    ]
    note(_write_csv(pandas.DataFrame(index_rows), output_path / "figure_index.csv"))

    payload = report_mod.build_json(
        dataset, comparisons_by_group, figures_by_group,
        input_path=str(input_path), output_path=str(output_path),
        generated_at=generated_at, versions=versions)
    payload["tables"] = {
        "metrics_summary": "metrics_summary.csv",
        "inventory": "inventory.csv",
        "variability": "variability.csv",
        "figure_index": "figure_index.csv",
    }
    json_path = report_mod.write_json(payload, output_path / "summary.json")

    if not args.quiet:
        print(f"experiments : {len(dataset.experiments)} "
              f"({', '.join(f'{k}={v}' for k, v in sorted(dataset.kinds().items()))})")
        print(f"provenance  : {len(comparisons_by_group)} group(s)")
        for group, comparisons in comparisons_by_group.items():
            available = sum(1 for c in comparisons if c.ok)
            print(f"  {group}: {available}/{len(comparisons)} analyses available")
        missing = payload["missing_analyses"]
        if missing:
            print("insufficient data for:")
            for item in missing:
                print(f"  - {item['group']} / {item['analysis']}: {item['reason']}")
        if dataset.excluded_synthetic:
            print(f"excluded    : {len(dataset.excluded_synthetic)} synthetic experiment(s)")
        print(f"\nreport   : {report_path}")
        print(f"summary  : {json_path}")
        print(f"tables   : {len(written)} CSV file(s)")
        if not args.no_figures:
            made = sum(1 for r in figures_by_group.values() for f in r if f.ok)
            print(f"figures  : {made} PNG file(s) in {figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
