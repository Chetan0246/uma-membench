#!/usr/bin/env python3
"""CTest entry point: runs the pipeline on the labelled synthetic dataset and checks
that every advertised artefact exists and that the "insufficient data" path is honest."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_here = Path(__file__).resolve()
REPO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else _here.parents[2]
OUT = (Path(sys.argv[2]).resolve() if len(sys.argv) > 2
       else _here.parents[2] / "build" / "analysis-report")
DATASET = REPO / "analysis" / "tests" / "data" / "SYNTHETIC_DEMO"


def main() -> int:
    if not DATASET.is_dir():
        print(f"generating synthetic dataset in {DATASET}")
        spec = importlib.util.spec_from_file_location(
            "make_synthetic", REPO / "analysis" / "make_synthetic_dataset.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.build(DATASET)

    spec = importlib.util.spec_from_file_location("analyze", REPO / "analysis" / "analyze.py")
    analyze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyze)

    code = analyze.main(["--input", str(DATASET), "--output", str(OUT),
                         "--include-synthetic", "--dpi", "72", "--quiet"])
    if code != 0:
        print(f"pipeline exited {code}")
        return code

    required = ["report.md", "summary.json", "metrics_summary.csv", "inventory.csv",
                "variability.csv", "figure_index.csv"]
    missing = [name for name in required if not (OUT / name).is_file()]
    figures = sorted((OUT / "figures").glob("*.png"))
    if missing:
        print(f"missing artefacts: {missing}")
        return 1
    if len(figures) < 8:
        print(f"only {len(figures)} figures produced: {[f.name for f in figures]}")
        return 1

    payload = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    if not payload.get("synthetic_present"):
        print("synthetic dataset was not flagged in summary.json")
        return 1
    if len(payload.get("provenance", {})) != 2:
        print("expected two provenance groups in the synthetic dataset")
        return 1

    report = (OUT / "report.md").read_text(encoding="utf-8")
    for heading in ("## 1. Experimental setup", "## 4. Measurement methodology",
                    "## 6. Limitations", "## 7. Reproduction", "SYNTHETIC DATA INCLUDED"):
        if heading not in report:
            print(f"report is missing section: {heading}")
            return 1

    # The pipeline must refuse to present synthetic data as measurements by default.
    refused = analyze.main(["--input", str(DATASET), "--output", str(OUT / "refused")])
    if refused == 0:
        print("pipeline accepted a synthetic-only dataset without --include-synthetic")
        return 1

    print(f"ok: {len(figures)} figures, 2 provenance groups, report sections present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
