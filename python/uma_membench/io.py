"""Reading UMA-MemBench result directories.

Standard library only: analysis must work on a machine that has Python but no
scientific stack. Plotting (the one optional dependency) lives in plots.py.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

METADATA_FILE = "metadata.json"
RAW_FILE = "raw.csv"
SUMMARY_FILE = "summary.csv"

#: Columns that are numeric in raw.csv. Everything else stays a string.
_RAW_NUMERIC = ("run_index", "thread_id", "working_set_bytes", "stride_bytes", "threads", "value")
_SUMMARY_NUMERIC = (
    "thread_id",
    "n",
    "mean",
    "median",
    "stdev",
    "min",
    "max",
    "p05",
    "p95",
    "p99",
    "cv",
    "outliers",
)


def _coerce(row: dict, numeric: Sequence[str]) -> dict:
    out = {}
    for key, value in row.items():
        if key in numeric:
            try:
                out[key] = float(value)
            except (TypeError, ValueError):
                out[key] = value
        else:
            out[key] = value
    if "run_index" in out and isinstance(out["run_index"], float):
        out["run_index"] = int(out["run_index"])
    if "thread_id" in out and isinstance(out["thread_id"], float):
        out["thread_id"] = int(out["thread_id"])
    if "n" in out and isinstance(out["n"], float):
        out["n"] = int(out["n"])
    if "outliers" in out and isinstance(out["outliers"], float):
        out["outliers"] = int(out["outliers"])
    return out


def _read_csv(path: Path, numeric: Sequence[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [_coerce(row, numeric) for row in csv.DictReader(handle)]


@dataclass(frozen=True)
class Experiment:
    """One completed experiment: metadata plus its raw and summary tables."""

    path: Path
    metadata: dict
    raw: tuple[dict, ...]
    summary: tuple[dict, ...]

    @property
    def id(self) -> str:
        return self.metadata["experiment"]["id"]

    @property
    def backend(self) -> str:
        return self.metadata["backend"]["selected"]

    @property
    def workload(self) -> str:
        return self.metadata["workload"]["name"]

    @property
    def pattern(self) -> str:
        return self.metadata["workload"]["pattern"]

    @property
    def working_set_bytes(self) -> int:
        return int(self.metadata["workload"]["working_set_bytes"])

    @property
    def stride_bytes(self) -> int:
        return int(self.metadata["workload"]["stride_bytes"])

    @property
    def threads(self) -> int:
        return int(self.metadata["workload"]["threads"])

    @property
    def started_utc(self) -> str:
        return self.metadata["experiment"]["started_utc"]

    @property
    def metrics(self) -> tuple[str, ...]:
        seen: list[str] = []
        for row in self.raw:
            if row["metric"] not in seen:
                seen.append(row["metric"])
        return tuple(seen)

    def values(
        self,
        metric: str,
        *,
        phase: str = "measured",
        thread_id: int = -1,
        backend: str | None = None,
    ) -> list[float]:
        """Raw values for one metric.

        Defaults to the aggregate rows of the measured phase, which is what all
        statistics in summary.csv are computed from. Other phases are available
        explicitly: `prepare` holds allocation/initialization cost, `finalize` holds
        the verification result, `warmup` holds the discarded repetitions.

        `backend` matters for concurrent experiments: a CPU+GPU run keeps both
        streams in one raw.csv, and metric names such as `elapsed_ms` exist on both
        sides, so a metric-only filter would pool two different measurements.
        """
        return [
            float(row["value"])
            for row in self.raw
            if row["metric"] == metric
            and row["phase"] == phase
            and row["thread_id"] == thread_id
            and (backend is None or row.get("backend") == backend)
        ]

    def summary_row(self, metric: str, *, scope: str = "aggregate") -> dict | None:
        for row in self.summary:
            if row["metric"] == metric and row["scope"] == scope:
                return row
        return None


def is_complete(path: Path) -> bool:
    """metadata.json is written last, so its presence means the run finished."""
    path = Path(path)
    return (path / METADATA_FILE).is_file() and (path / RAW_FILE).is_file()


def load_experiment(path: str | Path) -> Experiment:
    path = Path(path)
    if not is_complete(path):
        raise FileNotFoundError(f"{path} is not a complete experiment directory")
    metadata = json.loads((path / METADATA_FILE).read_text(encoding="utf-8"))
    raw = tuple(_read_csv(path / RAW_FILE, _RAW_NUMERIC))
    summary_path = path / SUMMARY_FILE
    summary = tuple(_read_csv(summary_path, _SUMMARY_NUMERIC)) if summary_path.is_file() else ()
    return Experiment(path=path, metadata=metadata, raw=raw, summary=summary)


def iter_experiments(root: str | Path) -> Iterator[Experiment]:
    """Yields completed experiments under `root`, oldest first.

    Directories without metadata.json are skipped, not guessed at: an aborted run
    has no metadata by design.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    candidates: list[Path] = []
    if is_complete(root):
        candidates.append(root)
    candidates.extend(p for p in root.iterdir() if p.is_dir() and is_complete(p))
    loaded = [load_experiment(p) for p in candidates]
    loaded.sort(key=lambda e: (e.started_utc, e.id))
    yield from loaded


def load_all(root: str | Path) -> list[Experiment]:
    return list(iter_experiments(root))
