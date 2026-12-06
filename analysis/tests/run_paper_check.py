#!/usr/bin/env python3
"""End-to-end check of the M7 paper pipeline (registered as the `umb_paper_pipeline` CTest).

    python3 analysis/tests/run_paper_check.py <repo_root> <output_dir>

Builds the **synthetic** fixture dataset (it says so in every metadata.json), then runs the
whole paper path on it: Modeled NMC tables, all four figures, and the dataset audit. Fails
loudly when a figure is missing, when a PDF is not the declared column width, or when the
audit does not reject what it should.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from umb_analysis import nmc_model as nmc  # noqa: E402
from umb_analysis import paper_figures as pf  # noqa: E402
import audit_paper_dataset as audit  # noqa: E402
import test_paper_figures as fixtures  # noqa: E402

EXPECTED_WIDTHS = {
    "fig1_op_taxonomy_efficiency": pf.DOUBLE_COLUMN_IN,
    "fig2_cpu_vs_gpu_breakeven": pf.SINGLE_COLUMN_IN,
    "fig3_uma_contention_shift": pf.SINGLE_COLUMN_IN,
    "fig4_nmc_breakeven_regions": pf.DOUBLE_COLUMN_IN,
}


def page_width_in(path: Path) -> float:
    box = re.search(rb"/MediaBox\s*\[([^\]]+)\]", path.read_bytes()).group(1).split()
    return float(box[2]) / 72.0


def main(argv: list[str]) -> int:
    output = Path(argv[2] if len(argv) > 2 else "paper-check")
    output.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        dataset = Path(tmp) / "dataset"
        dataset.mkdir()
        fixtures.build_fixture(dataset)

        tables = nmc.write_tables(dataset, output / "tables")
        for name in ("modeled_nmc_times.csv", "modeled_nmc_breakeven.csv",
                     "modeled_nmc_calibration.csv", "modeled_nmc_contention.csv"):
            if name not in tables:
                failures.append(f"missing table {name}")
            elif not name.startswith("modeled_nmc"):
                failures.append(f"table {name} is not labelled as modelled")

        results = pf.build_all(dataset, output / "figures", include_synthetic=True)
        produced = {result.key: result for result in results}
        for key, width in EXPECTED_WIDTHS.items():
            result = produced.get(key)
            if result is None or not result.ok:
                failures.append(f"{key}: {None if result is None else result.reason}")
                continue
            actual = page_width_in(Path(result.path))
            if abs(actual - width) > 0.02:
                failures.append(f"{key}: page width {actual:.3f} in != {width} in")
            if key.startswith("fig4") and nmc.LABEL not in result.title:
                failures.append(f"{key}: title is not labelled '{nmc.LABEL}'")

        payload, summary = audit.audit(dataset, output / "audit", include_synthetic=True)
        if payload["verdict"] != "pass":
            failures.append(f"fixture audit failed: {payload['findings'][:3]}")
        if not payload["checks"]["deterministic_regeneration"]["ok"]:
            failures.append("Modeled NMC regeneration is not deterministic")
        if summary["modeled_nmc"]["label"] != nmc.LABEL:
            failures.append("paper summary lost the Modeled NMC label")

        # The audit must reject a non-finite duration rather than average it in.
        broken = Path(tmp) / "broken"
        broken.mkdir()
        fixtures.build_fixture(broken, complete=False)
        raw = sorted(broken.rglob("raw.csv"))[0]
        lines = raw.read_text(encoding="utf-8").splitlines()
        patched = [lines[0]]
        for line in lines[1:]:
            cells = line.split(",")
            if len(cells) > 12 and cells[11] == "elapsed_ms":
                cells[12] = "0"
            patched.append(",".join(cells))
        raw.write_text("\n".join(patched) + "\n", encoding="utf-8")
        bad_payload, _ = audit.audit(broken, include_synthetic=True)
        if bad_payload["verdict"] != "fail":
            failures.append("audit accepted a zero-duration dataset")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print(f"ok: 4 figures at their declared column widths, {len(tables)} Modeled NMC tables, "
          f"audit pass/fail behaved as specified ({output})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
