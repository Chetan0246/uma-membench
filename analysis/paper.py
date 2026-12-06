#!/usr/bin/env python3
"""UMA-KVScope paper pipeline (M7).

    python3 analysis/paper.py --input <dataset> --output <paper_dir>

Reads a dataset directory (``metadata.json`` + ``raw.csv`` + ``contention.json`` +
``gpu_baseline.json``), and writes:

* ``modeled_nmc_times.csv`` / ``modeled_nmc_breakeven.csv`` / ``modeled_nmc_contention.csv``
  / ``modeled_nmc_calibration.csv`` — every Modeled NMC table is labelled as models;
* ``paper_tables.md`` — the same tables plus the provenance of every input;
* ``paper_figures.json`` — which figure was produced from which experiments, or why it was
  skipped;
* ``fig1..fig4`` — vector PDFs (and PNG previews) sized for the IEEE two-column layout.

Nothing is drawn or tabulated from data that does not exist: a missing series produces a
"skipped" record with a reason, exactly like ``analysis/analyze.py``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import sys
from pathlib import Path

import matplotlib
import numpy
import pandas

sys.path.insert(0, str(Path(__file__).resolve().parent))

from umb_analysis import nmc_model as nmc  # noqa: E402
from umb_analysis import paper_figures as pf  # noqa: E402
from umb_analysis.loader import load_dataset  # noqa: E402


def _versions() -> dict:
    return {
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
        "matplotlib": matplotlib.__version__,
        "python": platform.python_version(),
    }


def _markdown_table(frame: pandas.DataFrame, max_rows: int = 40, max_cols: int = 14) -> str:
    """Minimal Markdown table writer (no tabulate dependency on the reference machine)."""
    view = frame.head(max_rows).iloc[:, :max_cols]

    def cell(value) -> str:
        if isinstance(value, float):
            if value != value:  # NaN
                return "n/a"
            return f"{value:.4g}"
        return str(value)

    header = "| " + " | ".join(str(c) for c in view.columns) + " |"
    rule = "|" + "|".join(["---"] * len(view.columns)) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |"
            for row in view.itertuples(index=False, name=None)]
    trailer = ""
    if len(frame) > max_rows:
        trailer = f"\n\n_showing {max_rows} of {len(frame)} rows; the CSV has all of them._"
    return "\n".join([header, rule] + body) + trailer


def _write_tables_markdown(frames: dict[str, pandas.DataFrame], path: Path,
                           dataset: str, generated_at: str, versions: dict,
                           notes: list[str]) -> None:
    lines = [
        "# UMA-KVScope paper tables",
        "",
        f"- dataset: `{dataset}`",
        f"- generated: {generated_at}",
        f"- versions: " + ", ".join(f"{k}={v}" for k, v in sorted(versions.items())),
        f"- every number whose column starts with **{nmc.LABEL}** is a model output, "
        "not a measurement.",
        "",
    ]
    for note in notes:
        lines.append(f"- note: {note}")
    for name, frame in frames.items():
        lines += ["", f"## {name}", ""]
        if frame.empty:
            lines.append("_no rows: the dataset does not contain what this table needs._")
            continue
        lines.append(_markdown_table(frame))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UMA-KVScope paper artefact pipeline")
    parser.add_argument("--input", default="samples", help="dataset root (default: samples)")
    parser.add_argument("--output", default="reports/paper", help="output root")
    parser.add_argument("--dpi", type=int, default=300, help="PNG preview resolution")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output)
    try:
        dataset = load_dataset(input_path)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not dataset.experiments:
        print(f"error: no usable experiments under {input_path}", file=sys.stderr)
        return 3

    output_path.mkdir(parents=True, exist_ok=True)
    generated_at = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    written = nmc.write_tables(input_path, output_path)
    frames = {name: pandas.read_csv(path) for name, path in sorted(written.items())}

    inputs = pf.load_inputs(input_path)
    summary = {
        "dataset": str(input_path),
        "generated_at": generated_at,
        "versions": _versions(),
        "experiments": len(dataset.experiments),
        "modeled_nmc": {
            "label": nmc.LABEL,
            "b_host_peak_gbps": inputs.calibration.b_host_peak_gbps,
            "b_host_peak_source": inputs.calibration.b_host_peak_source,
            "random_over_sequential_anchor": inputs.calibration.random_over_sequential,
            "grid": {
                "m_bw": list(nmc.M_BW_GRID),
                "t_launch_us": list(nmc.T_LAUNCH_US_GRID),
                "alpha_coalesced": 1.0,
                "alpha_irregular": list(nmc.ALPHA_GRID),
                "f_nmc_fractions_of_f_gpu_peak": list(nmc.F_NMC_FRACTIONS),
            },
        },
        "gpu_baseline": None if inputs.baseline is None else {
            "b_gpu_peak_gbps": inputs.baseline.b_gpu_peak_gbps,
            "t_dispatch_min_ms": inputs.baseline.t_dispatch_min_ms,
            "f_gpu_peak_gflops": inputs.baseline.f_gpu_peak_gflops,
            "measured_at": inputs.baseline.measured_at,
        },
        "notes": inputs.notes,
    }

    if not args.no_figures:
        results = pf.build_all(input_path, output_path, args.dpi)
        index = pf.figure_index(results)
        index.to_csv(output_path / "paper_figures.csv", index=False)
        summary["figures"] = json.loads(index.to_json(orient="records"))
    (output_path / "paper_generation.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    _write_tables_markdown(frames, output_path / "paper_tables.md", str(input_path),
                           generated_at, _versions(), inputs.notes)

    if not args.quiet:
        print(f"experiments : {len(dataset.experiments)}")
        print(f"{nmc.LABEL} B_host_peak: {inputs.calibration.b_host_peak_gbps:g} GB/s "
              f"({inputs.calibration.b_host_peak_source})")
        for name, frame in frames.items():
            print(f"table       : {name} ({len(frame)} rows)")
        if not args.no_figures:
            for record in summary["figures"]:
                status = record["status"]
                detail = record["reason"] or record["path"]
                print(f"figure      : {record['figure']} [{status}] {detail}")
        print(f"written     : {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
