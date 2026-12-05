"""Markdown report and machine-readable JSON summary."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import pandas as pd

from .figures import FigureResult
from .loader import Dataset, Experiment
from .summary import Comparison, describe

LIMITATIONS_STATIC = [
    "**No hardware counters.** Uncore PMU counters (`amd_umc`, `amd_l3`, `amd_df`) are not "
    "available to an unprivileged process on the reference machine (`perf_event_paranoid=2`), so "
    "no figure or table in this report is DRAM traffic or DRAM bandwidth. Every rate is an "
    "*effective* rate over the byte definition recorded in the experiment metadata.",
    "**Clocks and affinity are not pinned.** CPU frequency is governed by amd-pstate with the "
    "recorded EPP profile; per-repetition `cv` is reported for every statistic. Comparisons "
    "between runs therefore include frequency variation, which the contention analyses quantify "
    "explicitly where clock samples exist.",
    "**Synthetic data is not hardware data.** Synthetic KV buffers are generated from a seed and "
    "are not a validated model of any real KV cache; synthetic datasets are excluded unless "
    "explicitly included, and are labelled everywhere they appear.",
    "**Statistics are descriptive.** Medians, spreads and ratios describe these runs on this "
    "machine; no significance testing is performed and no causal claim is made from a ratio.",
    "**Outliers are never removed.** The IQR outlier *count* is reported next to each statistic so "
    "a reader can judge the distribution; the raw values remain in `raw.csv` and in "
    "`variability.csv`.",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _md_table(frame: pd.DataFrame, columns: Sequence[str], max_rows: int = 25) -> str:
    if frame is None or frame.empty:
        return "_(no rows)_\n"
    cols = [c for c in columns if c in frame.columns]
    subset = frame[cols].head(max_rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in subset.iterrows():
        cells = []
        for column in cols:
            value = row[column]
            if isinstance(value, float):
                cells.append("" if value != value else f"{value:.6g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    if len(frame) > max_rows:
        lines.append(f"\n_{len(frame) - max_rows} further rows in the CSV file._")
    return "\n".join(lines) + "\n"


def _repro_command(experiment: Experiment) -> str:
    """Reconstructs a CLI invocation from the recorded metadata."""
    metadata = experiment.metadata
    workload = metadata.get("workload", {})
    kv = metadata.get("kv")
    if kv:
        geometry = kv.get("geometry", {})
        selection = kv.get("selection", {})
        parts = [
            "uma-bench kv",
            f"--op {kv.get('op', 'scan')}",
            f"--tokens {geometry.get('tokens', 0)}",
            f"--layers {geometry.get('layers', 0)}",
            f"--kv-heads {geometry.get('kv_heads', 0)}",
            f"--head-dim {geometry.get('head_dim', 0)}",
            f"--block-tokens {geometry.get('block_tokens', 0)}",
            f"--dtype {kv.get('dtype', 'fp16')}",
            f"--access {kv.get('access', 'sequential')}",
            (f"--selected-blocks {selection.get('selected_blocks')}"
             if selection.get("selected_blocks") else
             f"--selection-ratio {selection.get('selection_ratio', 0.05)}"),
            ("" if metadata.get("memory_budget_bytes") in (None, 2 * 1024**3)
             else f"--max-size {metadata['memory_budget_bytes']}B"),
            ("" if kv.get("validation", {}).get("enabled", True) else "--no-validate"),
            f"--threads {workload.get('threads', 0)}",
            f"--warmup {workload.get('warmup_repetitions', 0)}",
            f"--repetitions {workload.get('measured_repetitions', 0)}",
            f"--seed {workload.get('seed', 0)}",
            "--force",
        ]
        return " ".join(part for part in parts if part)

    contention = metadata.get("contention")
    if contention:
        cpu = contention.get("cpu", {})
        gpu = contention.get("gpu", {})
        parts = [
            "uma-bench contention",
            f"--cpu-workload {cpu.get('workload', 'sequential-read')}",
            f"--cpu-size {cpu.get('working_set_bytes', 0)}B",
            f"--threads {cpu.get('threads', 0)}",
            f"--gpu-workload {gpu.get('workload', 'strided-read')}",
            f"--gpu-size {gpu.get('working_set_bytes', 0)}B",
            f"--gpu-stride {gpu.get('stride_bytes', 8)}B",
            f"--warmup {workload.get('warmup_repetitions', 0)}",
            f"--repetitions {workload.get('measured_repetitions', 0)}",
            f"--scenario {contention.get('scenario', 'scenario')}",
            f"--order-seed {contention.get('order_seed', 0)}",
            f"--cooldown-ms {contention.get('cooldown_ms', 0)}",
            f"--sets {contention.get('sets', 1)}",
            ("" if contention.get("randomized_order", True) else "--no-randomize-order"),
            ("" if metadata.get("memory_budget_bytes") in (None, 2 * 1024**3)
             else f"--max-size {metadata['memory_budget_bytes']}B"),
            "--force",
        ]
        return " ".join(p for p in parts if p)

    cli = "gpu" if experiment.backend == "vulkan" else "cpu"
    return (
        f"uma-bench {cli} --workload {workload.get('cli_name', experiment.workload)} "
        f"--size {workload.get('working_set_bytes', 0)}B "
        f"--stride {workload.get('stride_bytes', 0)}B "
        f"--threads {workload.get('threads', 0)} "
        f"--warmup {workload.get('warmup_repetitions', 0)} "
        f"--repetitions {workload.get('measured_repetitions', 0)} "
        f"--seed {workload.get('seed', 0)}"
        + ("" if workload.get("read_accumulators", 4) == 4
           else f" --accumulators {workload['read_accumulators']}")
        + ("" if metadata.get("memory_budget_bytes") in (None, 2 * 1024**3)
           else f" --max-size {metadata['memory_budget_bytes']}B")
        + " --force"
    )


def _group_sections(dataset: Dataset, comparisons_by_group: dict[str, list[Comparison]],
                    figures_by_group: dict[str, list[FigureResult]], metrics: pd.DataFrame,
                    inventory: pd.DataFrame, max_rows: int) -> str:
    labels = dataset.provenance_labels()
    out: list[str] = []

    for group_key in sorted(comparisons_by_group):
        label = labels.get(group_key, group_key)
        group_experiments = [e for e in dataset.experiments if e.provenance == group_key]
        out.append(f"### Provenance group `{group_key}`\n")
        out.append(f"{label}\n")
        out.append(f"{len(group_experiments)} experiments in this group.\n")

        hardware = group_experiments[0].metadata.get("hardware", {}) if group_experiments else {}
        software = group_experiments[0].metadata.get("software", {}) if group_experiments else {}
        cpu = hardware.get("cpu", {})
        memory = hardware.get("memory", {})
        out.append("| Configuration | Value |\n|---|---|")
        for name, value in [
            ("CPU", cpu.get("model_name", "")),
            ("family / model / stepping", f"{cpu.get('family', '')} / {cpu.get('model', '')} / "
                                          f"{cpu.get('stepping', '')}"),
            ("cores / threads", f"{cpu.get('physical_cores', '')} physical / "
                                f"{cpu.get('logical_cpus', '')} logical"),
            ("caches", ", ".join(f"{c['level']}={int(c['size_bytes']) // 1024} KiB×{c['instances']}"
                                 for c in cpu.get("caches", [])[:4])),
            ("governor / EPP", f"{cpu.get('scaling_governor', '')} / "
                               f"{cpu.get('energy_performance_preference', '')}"),
            ("memory", f"{int(memory.get('total_bytes', 0)) / 2**30:.2f} GiB, "
                       f"THP {memory.get('transparent_hugepage', '?')}"),
            ("kernel", hardware.get("kernel", "")),
            ("compiler / build", f"{software.get('compiler', '')} / "
                                 f"{software.get('build_type', '')}"),
            ("-march", software.get("march", "")),
            ("GPU device / driver", f"{(group_experiments[0].metadata.get('gpu') or {}).get('device_name', 'not probed')} "
                                    f"/ {(group_experiments[0].metadata.get('gpu') or {}).get('driver_info', '')}"),
        ]:
            out.append(f"| {name} | {value} |")
        out.append("")

        for comparison in comparisons_by_group[group_key]:
            out.append(f"#### {comparison.name.replace('_', ' ')}\n")
            if not comparison.ok:
                out.append(f"**Not available.** {comparison.reason}\n")
                continue
            table = comparison.table
            out.append(_md_table(table, list(table.columns), max_rows=max_rows))
            figure = next((f for f in figures_by_group.get(group_key, [])
                           if f.key.split("_", 1)[1].replace("working_set", "working_set")
                           and _figure_matches(f.key, comparison.name)), None)
            if figure is not None and figure.ok:
                out.append(f"\n![{figure.title}](figures/{figure.path.name})\n")
                out.append(f"_Figure: {figure.title}. Experiments: "
                           f"{', '.join(f'`{i}`' for i in figure.experiment_ids[:12])}"
                           f"{' …' if len(figure.experiment_ids) > 12 else ''}_\n")
            elif figure is not None:
                out.append(f"_Figure skipped: {figure.reason}_\n")
        out.append("")

    return "\n".join(out)


_FIGURE_FOR_COMPARISON = {
    "working_set_vs_throughput": "01_working_set_vs_throughput",
    "working_set_vs_latency": "02_working_set_vs_latency",
    "access_pattern_comparison": "03_sequential_vs_random",
    "stride_vs_throughput": "04_stride_vs_throughput",
    "threads_vs_throughput": "05_threads_vs_throughput",
    "backend_comparison": "06_backend_comparison",
    "interference": "07_interference",
    "kv_comparison": "08_kv_operations",
}


def _figure_matches(figure_key: str, comparison_name: str) -> bool:
    return _FIGURE_FOR_COMPARISON.get(comparison_name) == figure_key


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def build_markdown(dataset: Dataset, comparisons_by_group: dict[str, list[Comparison]],
                   figures_by_group: dict[str, list[FigureResult]], metrics: pd.DataFrame,
                   inventory: pd.DataFrame, *, input_path: str, output_path: str,
                   generated_at: str, versions: dict, max_rows: int = 25) -> str:
    lines: list[str] = []
    lines.append("# UMA-MemBench analysis report\n")
    if dataset.has_synthetic():
        lines.append("> ## ⚠ SYNTHETIC DATA INCLUDED\n>\n"
                     "> This dataset contains experiments marked `synthetic: true`. Their numbers "
                     "come from a generator, **not from hardware measurements**. They are labelled "
                     "`synthetic=True` in every table and must not be cited as measurements.\n")
    lines.append(f"Generated: `{generated_at}`  \n"
                 f"Input: `{input_path}`  \n"
                 f"Output: `{output_path}`  \n"
                 f"Tool versions: pandas {versions['pandas']}, matplotlib {versions['matplotlib']}, "
                 f"numpy {versions['numpy']}, pipeline {versions['pipeline']}\n")

    # 1. setup ------------------------------------------------------------
    kinds = dataset.kinds()
    backends = sorted({e.backend for e in dataset.experiments})
    workloads = sorted({e.workload for e in dataset.experiments})
    lines.append("## 1. Experimental setup\n")
    lines.append(f"* Experiments loaded: **{len(dataset.experiments)}** "
                 f"({', '.join(f'{k}: {v}' for k, v in sorted(kinds.items()))}).")
    lines.append(f"* Backends represented: {', '.join(backends) or 'none'}.")
    lines.append(f"* Workloads represented: {', '.join(workloads) or 'none'}.")
    if dataset.excluded_synthetic:
        lines.append(f"* Excluded synthetic experiments: {len(dataset.excluded_synthetic)} "
                     f"(use `--include-synthetic` to include them, clearly labelled).")
    if dataset.unreadable:
        lines.append(f"* Unreadable directories: {len(dataset.unreadable)} "
                     "(listed in `summary.json` → `unreadable`).")
    lines.append(f"* Provenance groups (distinct hardware/software configurations): "
                 f"**{len(dataset.by_provenance())}**. Results are never aggregated across them.\n")

    # 2. hardware / software ---------------------------------------------
    lines.append("## 2. Hardware and software configuration\n")
    lines.append("Each group is a distinct configuration; a figure never mixes two groups. "
                 "Full details are in `summary.json` → `provenance` and in each experiment's "
                 "`metadata.json`.\n")
    lines.append("| Group | CPU | Kernel | -march | Compiler | Governance | GPU | Experiments |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for group_key, experiments in sorted(dataset.by_provenance().items()):
        metadata = experiments[0].metadata
        cpu = metadata.get("hardware", {}).get("cpu", {})
        software = metadata.get("software", {})
        gpu = metadata.get("gpu", {})
        lines.append(
            f"| `{group_key}` | {cpu.get('model_name', '')} | "
            f"{metadata.get('hardware', {}).get('kernel', '')} | "
            f"{software.get('march', '')} | {software.get('compiler', '')} | "
            f"{cpu.get('scaling_governor', '')}/{cpu.get('energy_performance_preference', '')} | "
            f"{gpu.get('device_name', 'not probed')} | {len(experiments)} |"
        )
    lines.append("")

    # 3. workload definitions --------------------------------------------
    lines.append("## 3. Workload definitions\n")
    lines.append("Byte accounting is defined per workload and repeated verbatim in every result "
                 "file (`metadata.workload.bytes_transferred_definition`, "
                 "`metadata.kv.traffic.definition`).\n")
    seen: dict[str, str] = {}
    for experiment in dataset.experiments:
        key = experiment.workload
        if key in seen:
            continue
        definition = (experiment.metadata.get("workload", {}).get("bytes_transferred_definition")
                      or (experiment.metadata.get("kv") or {}).get("traffic", {}).get("definition")
                      or "")
        seen[key] = definition
    if seen:
        lines.append("| Workload | Byte definition |\n|---|---|")
        for workload, definition in sorted(seen.items()):
            lines.append(f"| `{workload}` | {definition or '_(not recorded)_'} |")
        lines.append("")
    kv_ops = sorted({(e.metadata.get("kv") or {}).get("op", "") for e in dataset.experiments}
                    - {""})
    if kv_ops:
        lines.append(f"KV-shaped operations present: {', '.join(f'`{o}`' for o in kv_ops)} "
                     "(layout and traffic rules: `docs/kv_workload_model.md`).\n")

    # 4. methodology ------------------------------------------------------
    lines.append("## 4. Measurement methodology\n")
    lines.append("* **Statistics source**: `raw.csv`, rows with `phase = measured` and "
                 "`thread_id = -1` (aggregate). Setup (`alloc_ms`, `init_ms`, `reference_ms`) and "
                 "verification (`verify_ms`, `verify_ok`) rows are excluded from every statistic.")
    lines.append("* **Reported statistics**: n, mean, median, sample standard deviation (n−1), "
                 "min, max, p05/p95/p99, coefficient of variation, and the IQR outlier *count*.")
    lines.append("* **Outliers**: counted, never removed. `variability.csv` keeps every raw value "
                 "as a semicolon-separated list.")
    lines.append("* **Missing measurements**: each analysis is either produced or listed as "
                 "*insufficient data* with the reason; nothing is interpolated or inferred.")
    lines.append("* **Configuration mixing**: every table row carries `provenance`; figures are "
                 "built per group.\n")

    # 5. results ----------------------------------------------------------
    lines.append("## 5. Results\n")
    lines.append(_group_sections(dataset, comparisons_by_group, figures_by_group, metrics,
                                 inventory, max_rows))
    lines.append("### Figures\n")
    lines.append("| Figure | Status | Experiments | Note |\n|---|---|---|---|")
    for group_key, results in sorted(figures_by_group.items()):
        for result in results:
            link = f"[{result.path.name}](figures/{result.path.name})" if result.ok else "—"
            note = "" if result.ok else result.reason
            count = len(result.experiment_ids)
            lines.append(f"| {result.title} (`{group_key}`) | {('available ' + link) if result.ok else 'skipped'} "
                         f"| {count} | {note} |")
    lines.append("")

    # 6. limitations ------------------------------------------------------
    lines.append("## 6. Limitations\n")
    lines.append("### Data-driven\n")
    missing = [(group, c) for group, comps in comparisons_by_group.items()
               for c in comps if not c.ok]
    if missing:
        for group, comparison in missing:
            lines.append(f"* **{comparison.name}** (`{group}`) is not available: {comparison.reason}")
    else:
        lines.append("* Every requested analysis had enough data in this dataset.")
    if dataset.excluded_synthetic:
        lines.append(f"* {len(dataset.excluded_synthetic)} synthetic experiment(s) were excluded "
                     "by default and are not part of any figure or table here.")
    lines.append("\n### Methodological\n")
    for item in LIMITATIONS_STATIC:
        lines.append(f"* {item}")
    lines.append("")

    # 7. reproduction -----------------------------------------------------
    lines.append("## 7. Reproduction\n")
    lines.append("```sh\n# regenerate this report from the same results directory\n"
                 f"python3 analysis/analyze.py --input {input_path} --output {output_path}\n```\n")
    lines.append("Per-experiment commands reconstructed from the recorded metadata "
                 "(see `inventory.csv` for the full list):\n")
    lines.append("```sh")
    for experiment in dataset.experiments[:20]:
        lines.append(f"# {experiment.experiment_id}")
        lines.append(_repro_command(experiment) + f" --out {output_path}/reproduced")
    if len(dataset.experiments) > 20:
        lines.append(f"# … {len(dataset.experiments) - 20} more in inventory.csv")
    lines.append("```\n")

    # appendix -----------------------------------------------------------
    lines.append("## Appendix A — experiment inventory\n")
    lines.append(_md_table(inventory, ["experiment_id", "kind", "backend", "workload", "pattern",
                                       "working_set_bytes", "stride_bytes", "threads",
                                       "repetitions", "provenance"], max_rows=max_rows))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# json
# ---------------------------------------------------------------------------
def build_json(dataset: Dataset, comparisons_by_group: dict[str, list[Comparison]],
               figures_by_group: dict[str, list[FigureResult]], *, input_path: str,
               output_path: str, generated_at: str, versions: dict) -> dict:
    def jsonable(value):
        if isinstance(value, float):
            return None if value != value else value
        return value

    def table_records(frame: pd.DataFrame | None) -> list[dict]:
        if frame is None or frame.empty:
            return []
        return [{k: jsonable(v) for k, v in record.items()} for record in frame.to_dict("records")]

    payload = {
        "schema": "uma-membench/analysis/1.0",
        "generated_at": generated_at,
        "input": input_path,
        "output": output_path,
        "tool_versions": versions,
        "synthetic_present": dataset.has_synthetic(),
        "excluded_synthetic": [str(p) for p in dataset.excluded_synthetic],
        "unreadable": [{"path": str(p), "reason": r} for p, r in dataset.unreadable],
        "experiment_count": len(dataset.experiments),
        "kinds": dataset.kinds(),
        "provenance": {
            group: {
                "label": dataset.provenance_labels().get(group, group),
                "experiments": [e.experiment_id for e in experiments],
                "hardware": experiments[0].metadata.get("hardware", {}) if experiments else {},
                "software": experiments[0].metadata.get("software", {}) if experiments else {},
                "comparisons": [
                    {
                        "name": comparison.name,
                        "status": comparison.status,
                        "reason": comparison.reason,
                        "rows": table_records(comparison.table),
                    }
                    for comparison in comparisons_by_group.get(group, [])
                ],
                "figures": [
                    {
                        "key": result.key,
                        "title": result.title,
                        "status": result.status,
                        "path": str(result.path) if result.path else None,
                        "reason": result.reason,
                        "experiments": result.experiment_ids,
                    }
                    for result in figures_by_group.get(group, [])
                ],
            }
            for group, experiments in sorted(dataset.by_provenance().items())
        },
        "missing_analyses": [
            {"group": group, "analysis": comparison.name, "reason": comparison.reason}
            for group, comparisons in comparisons_by_group.items()
            for comparison in comparisons
            if not comparison.ok
        ],
        "limitations": LIMITATIONS_STATIC,
        "reproduction": {
            "pipeline": f"python3 analysis/analyze.py --input {input_path} --output {output_path}",
            "experiments": [
                {"experiment_id": e.experiment_id, "command": _repro_command(e),
                 "path": str(e.path)}
                for e in dataset.experiments
            ],
        },
    }
    return payload


def write_json(payload: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")
    return path
