"""Loading UMA-MemBench result directories into pandas.

Rules enforced here (and relied on by every analysis):

* statistics come from ``raw.csv`` (``phase == "measured"``, ``thread_id == -1``);
  ``prepare`` / ``warmup`` / ``finalize`` rows are never mixed into them;
* every experiment is tagged with a **provenance key** derived from the recorded
  hardware and software configuration, so results from different machines or build
  flags can never be silently aggregated;
* synthetic datasets are recognised and excluded unless explicitly allowed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

RAW_COLUMNS = [
    "experiment_id",
    "timestamp_utc",
    "phase",
    "run_index",
    "thread_id",
    "backend",
    "workload",
    "pattern",
    "working_set_bytes",
    "stride_bytes",
    "threads",
    "metric",
    "value",
    "unit",
]

#: Metrics that exist for bookkeeping, not as measurements.
NON_MEASUREMENT_METRICS = frozenset(
    {
        "alloc_ms",
        "init_ms",
        "bytes_allocated",
        "verify_ms",
        "verify_ok",
        "verify_elements_checked",
        "reference_ms",
        "selection_prep_ms",
        "reference_blocks",
    }
)

#: Fields that define "the same hardware and software configuration".
PROVENANCE_FIELDS = (
    ("hardware", "cpu", "model_name"),
    ("hardware", "cpu", "family"),
    ("hardware", "cpu", "model"),
    ("hardware", "kernel"),
    ("software", "march"),
    ("software", "compiler"),
    ("software", "build_type"),
    ("hardware", "cpu", "scaling_governor"),
    ("hardware", "cpu", "energy_performance_preference"),
    ("gpu", "device_name"),
    ("gpu", "driver_name"),
    ("gpu", "driver_info"),
)


@dataclass
class Experiment:
    """One experiment directory: metadata, raw rows and derived identity."""

    path: Path
    experiment_id: str
    metadata: dict
    raw: pd.DataFrame
    kind: str  # memory | kv | contention
    provenance: str
    provenance_label: str
    synthetic: bool

    @property
    def backend(self) -> str:
        return str(self.metadata.get("backend", {}).get("selected", "unknown"))

    @property
    def workload(self) -> str:
        return str(self.metadata.get("workload", {}).get("name", "unknown"))

    @property
    def pattern(self) -> str:
        return str(self.metadata.get("workload", {}).get("pattern", "unknown"))

    @property
    def threads(self) -> int:
        return int(self.metadata.get("workload", {}).get("threads", 0) or 0)

    @property
    def working_set_bytes(self) -> int:
        return int(self.metadata.get("workload", {}).get("working_set_bytes", 0) or 0)

    @property
    def stride_bytes(self) -> int:
        return int(self.metadata.get("workload", {}).get("stride_bytes", 0) or 0)

    @property
    def repetitions(self) -> int:
        return int(self.metadata.get("workload", {}).get("measured_repetitions", 0) or 0)

    @property
    def warmup(self) -> int:
        return int(self.metadata.get("workload", {}).get("warmup_repetitions", 0) or 0)

    @property
    def started_utc(self) -> str:
        return str(self.metadata.get("experiment", {}).get("started_utc", ""))

    @property
    def kv(self) -> dict | None:
        return self.metadata.get("kv")

    def measured(self) -> pd.DataFrame:
        """Measured aggregate rows only — the basis of every statistic."""
        frame = self.raw
        if frame.empty:
            return frame
        return frame[(frame["phase"] == "measured") & (frame["thread_id"] == -1)]

    def metrics(self) -> list[str]:
        frame = self.measured()
        if frame.empty:
            return []
        return sorted(set(frame["metric"]) - NON_MEASUREMENT_METRICS)

    def values(self, metric: str, backend: str | None = None) -> list[float]:
        frame = self.measured()
        if frame.empty or metric not in set(frame["metric"]):
            return []
        subset = frame[frame["metric"] == metric]
        if backend is not None:
            subset = subset[subset["backend"] == backend]
        return [float(v) for v in subset.sort_values("run_index")["value"].tolist()]


@dataclass
class Dataset:
    experiments: list[Experiment] = field(default_factory=list)
    excluded_synthetic: list[Path] = field(default_factory=list)
    unreadable: list[tuple[Path, str]] = field(default_factory=list)
    contention_reports: list[Path] = field(default_factory=list)

    def by_provenance(self) -> dict[str, list[Experiment]]:
        groups: dict[str, list[Experiment]] = {}
        for experiment in self.experiments:
            groups.setdefault(experiment.provenance, []).append(experiment)
        return groups

    def provenance_labels(self) -> dict[str, str]:
        labels: dict[str, str] = {}
        for experiment in self.experiments:
            labels.setdefault(experiment.provenance, experiment.provenance_label)
        return labels

    def has_synthetic(self) -> bool:
        return any(e.synthetic for e in self.experiments)

    def kinds(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for experiment in self.experiments:
            counts[experiment.kind] = counts.get(experiment.kind, 0) + 1
        return counts


def _dig(metadata: dict, path: Iterable[str]) -> str:
    node: object = metadata
    for key in path:
        if not isinstance(node, dict):
            return ""
        node = node.get(key, "")
    return "" if node is None else str(node)


def provenance_of(metadata: dict) -> tuple[str, str]:
    """Stable key + human-readable label for a hardware/software configuration."""
    parts = [f"{'.'.join(path)}={_dig(metadata, path)}" for path in PROVENANCE_FIELDS]
    joined = "|".join(parts)
    key = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]
    cpu = _dig(metadata, ("hardware", "cpu", "model_name")) or "unknown-cpu"
    kernel = _dig(metadata, ("hardware", "kernel")) or "unknown-kernel"
    march = _dig(metadata, ("software", "march")) or "unknown-march"
    compiler = _dig(metadata, ("software", "compiler")) or "unknown-compiler"
    gpu = _dig(metadata, ("gpu", "device_name")) or "no-gpu-probed"
    return key, f"{key}: {cpu} / {kernel} / {march} / {compiler} / {gpu}"


def is_synthetic(metadata: dict) -> bool:
    """Synthetic datasets must say so; anything else is treated as measured."""
    if metadata.get("synthetic") is True:
        return True
    if str(metadata.get("data_kind", "")).lower() == "synthetic":
        return True
    hardware = metadata.get("hardware", {})
    return str(hardware.get("synthetic", "")).lower() in {"true", "1", "yes"}


def _classify(metadata: dict) -> str:
    if "kv" in metadata:
        return "kv"
    if "contention" in metadata:
        return "contention"
    return "memory"


def load_experiment(path: Path) -> Experiment:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(path / "raw.csv")
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path}/raw.csv is missing columns: {', '.join(missing)}")
    raw = raw[RAW_COLUMNS].copy()
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw["thread_id"] = pd.to_numeric(raw["thread_id"], errors="coerce").fillna(-1).astype(int)
    raw["run_index"] = pd.to_numeric(raw["run_index"], errors="coerce").fillna(0).astype(int)
    raw["phase"] = raw["phase"].astype(str)
    key, label = provenance_of(metadata)
    experiment_id = str(metadata.get("experiment", {}).get("id") or path.name)
    return Experiment(
        path=path,
        experiment_id=experiment_id,
        metadata=metadata,
        raw=raw,
        kind=_classify(metadata),
        provenance=key,
        provenance_label=label,
        synthetic=is_synthetic(metadata),
    )


def load_dataset(input_dir: str | Path, *, include_synthetic: bool = False) -> Dataset:
    """Discovers every directory containing ``metadata.json`` + ``raw.csv``."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {root}")

    dataset = Dataset()
    seen: set[Path] = set()
    for metadata_path in sorted(root.rglob("metadata.json")):
        directory = metadata_path.parent
        if directory in seen:
            continue
        seen.add(directory)
        if not (directory / "raw.csv").is_file():
            dataset.unreadable.append((directory, "metadata.json without raw.csv"))
            continue
        try:
            experiment = load_experiment(directory)
        except Exception as exc:  # noqa: BLE001 - reported, never silently skipped
            dataset.unreadable.append((directory, str(exc)))
            continue
        if experiment.synthetic and not include_synthetic:
            dataset.excluded_synthetic.append(directory)
            continue
        dataset.experiments.append(experiment)

    dataset.contention_reports = sorted(root.rglob("contention.json"))
    dataset.experiments.sort(key=lambda e: (e.started_utc, e.experiment_id))
    return dataset


def merge_raw(experiments: Iterable[Experiment]) -> pd.DataFrame:
    frames = []
    for experiment in experiments:
        frame = experiment.raw.copy()
        frame["provenance"] = experiment.provenance
        frame["kind"] = experiment.kind
        frame["synthetic"] = experiment.synthetic
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=RAW_COLUMNS + ["provenance", "kind", "synthetic"])
    return pd.concat(frames, ignore_index=True)
