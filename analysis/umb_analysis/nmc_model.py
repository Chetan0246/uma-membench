"""Parameterized **Modeled NMC** engine (M7).

What this is
------------
A *model*, not a measurement. It answers one question the measurements cannot: given a
near-memory-compute (NMC) device with an internal bandwidth multiplier ``m_bw`` over the
host's measured peak and a launch/coordination latency ``T_launch``, for which KV
operation and working-set size would it beat the best measured host (CPU or iGPU)?

    T_nmc_ms(o) = T_launch_ms
                  + max(total_bytes / (alpha_o * m_bw * B_host_peak),
                        flops / F_nmc) * 1e3

Every symbol is either *measured* on this machine or an explicitly stated assumption:

* ``B_host_peak``  measured CPU streaming-read peak (``--pin physical``, 1..8 threads);
                   falls back to the measured ``B_gpu_peak`` with a recorded note when no
                   CPU streaming run is in the dataset.
* ``F_gpu_peak``   measured GPU FLOP peak. The M5 baseline records it as *not calibrated*,
                   so the compute term is reported as unavailable rather than invented.
* ``m_bw``         2x / 4x / 8x grid (assumption).
* ``T_launch_us``  1 / 5 / 20 us grid (assumption).
* ``alpha_o``      1.0 for coalesced streaming ops (scan, scoring, quant); 0.25/0.50/0.75
                   for irregular ops (gather, compact, topk, metadata), with the measured
                   random-read/sequential-read ratio recorded as the anchor for the range.
* ``F_nmc``        0.1x / 0.25x of ``F_gpu_peak`` (conservative near-memory ALU tiers).

Boundary collapse (enforced by ``test_nmc_model.py``): with ``m_bw = 1``, ``alpha_o = 1``,
``T_launch_ms = T_dispatch_min``, ``B_host_peak = B_gpu_peak`` and ``F_nmc = F_gpu_peak``
the model *is* the M5 roofline, to floating-point noise. Anything that fails that test is
a modelling bug, not a result.

Naming rule: every emitted number derived from this model is labelled "Modeled NMC" in
its column, table and figure title, so a modelled value can never be read as measured.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from . import roofline
from .loader import Experiment, load_dataset

#: Mandatory label prefix for every model-derived number.
LABEL = "Modeled NMC"

#: Operation names as recorded in ``metadata.kv.op``.
OPS = (
    "full_block_scan",
    "block_scoring",
    "topk_selection",
    "gather_blocks",
    "copy_compact",
    "quant_dequant",
    "metadata_traversal",
)
#: Short names used in figures (the metadata spelling is the machine-readable one).
SHORT = {
    "full_block_scan": "scan",
    "block_scoring": "scoring",
    "topk_selection": "topk",
    "gather_blocks": "gather",
    "copy_compact": "compact",
    "quant_dequant": "quant",
    "metadata_traversal": "metadata",
}
#: Streaming ops walk the whole pool with coalesced accesses.
COALESCED = ("full_block_scan", "block_scoring", "quant_dequant")
#: Irregular ops index blocks or elements through a selection/order array.
IRREGULAR = tuple(op for op in OPS if op not in COALESCED)

M_BW_GRID = (2.0, 4.0, 8.0)
T_LAUNCH_US_GRID = (1.0, 5.0, 20.0)
ALPHA_GRID = (0.25, 0.50, 0.75)
F_NMC_FRACTIONS = (0.1, 0.25)

K_META_BYTES = 16
K_SCORE_BYTES = 4


# ---------------------------------------------------------------------------
# Geometry and traffic (mirrors src/kv/kv_model.cpp, §4 of kv_workload_model.md)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    tokens: int = 4096
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    block_tokens: int = 16
    element_bytes: int = 2  # fp16 storage

    @property
    def blocks_per_layer(self) -> int:
        return -(-self.tokens // self.block_tokens)

    @property
    def blocks(self) -> int:
        return self.layers * self.blocks_per_layer

    @property
    def elements_per_block(self) -> int:
        return self.block_tokens * self.kv_heads * self.head_dim

    @property
    def block_bytes(self) -> int:
        return self.elements_per_block * self.element_bytes

    @property
    def pool_bytes(self) -> int:
        return self.blocks * self.block_bytes

    @property
    def score_bytes(self) -> int:
        return self.blocks * K_SCORE_BYTES

    @property
    def metadata_bytes(self) -> int:
        return self.blocks * K_META_BYTES

    @property
    def elements(self) -> int:
        return self.blocks * self.elements_per_block


def selected_blocks(gen: Geometry, selectivity: float) -> int:
    """k = max(1, round(selectivity * blocks)) - the same rule the C++ spec uses."""
    return max(1, min(gen.blocks, int(round(selectivity * gen.blocks))))


def traffic(op: str, gen: Geometry, selectivity: float) -> tuple[float, float, float]:
    """(useful_bytes, total_bytes, flops) for one pass of ``op``.

    The byte definitions are the ones implemented in ``kv::expected_traffic`` and
    documented in ``docs/kv_workload_model.md`` §4. The FLOP counts are a *coarse* ALU
    count (one ALU operation per visited element, 2 for the scoring FMA, 4 for the
    quantize/dequantize chain, log2(blocks) comparisons per top-k slot). They exist only
    to make the compute-vs-bandwidth crossover visible; they are not a performance claim.
    """
    blocks = gen.blocks
    k = selected_blocks(gen, selectivity)
    eb = gen.element_bytes
    if op == "full_block_scan":
        useful = total = float(gen.pool_bytes)
        flops = float(gen.elements)
    elif op == "block_scoring":
        useful = total = float(gen.pool_bytes + gen.score_bytes)
        flops = 2.0 * gen.elements
    elif op == "topk_selection":
        useful = total = float(gen.score_bytes + k * 4)
        flops = float(blocks) * math.log2(max(2, blocks))
    elif op == "gather_blocks":
        useful = total = float(2 * k * gen.block_bytes)
        flops = 0.0
    elif op == "copy_compact":
        useful = total = float(2 * k * gen.block_bytes + 2 * k * K_META_BYTES)
        flops = 0.0
    elif op == "quant_dequant":
        n = k * gen.elements_per_block
        useful = float(n * eb + n * 4)
        total = useful + 2.0 * n
        flops = 4.0 * n
    elif op == "metadata_traversal":
        useful = total = float(blocks * K_META_BYTES)
        flops = 2.0 * blocks
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"unknown KV operation '{op}'")
    return useful, total, flops


# ---------------------------------------------------------------------------
# Model parameters and the time model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelParams:
    """One point of the parameter grid (plus the measured calibration it uses)."""

    m_bw: float = 4.0
    t_launch_us: float = 5.0
    alpha: float = 1.0
    b_host_peak_gbps: float = 0.0
    f_nmc_gflops: float | None = None

    @property
    def t_launch_ms(self) -> float:
        return self.t_launch_us / 1e3

    def describe(self) -> str:
        f = "unavailable" if self.f_nmc_gflops is None else f"{self.f_nmc_gflops:.1f} GFLOP/s"
        return (f"{LABEL}: m_bw={self.m_bw:g}x, T_launch={self.t_launch_us:g}us, "
                f"alpha={self.alpha:g}, B_host_peak={self.b_host_peak_gbps:g} GB/s, "
                f"F_nmc={f}")


def t_nmc_ms(total_bytes: float, flops: float, params: ModelParams) -> float:
    """The one equation of the model. Units: bytes, FLOPs -> milliseconds."""
    if params.b_host_peak_gbps <= 0.0:
        raise ValueError(f"{LABEL} needs a positive B_host_peak (got {params.b_host_peak_gbps})")
    memory_s = (float(total_bytes) /
                (params.alpha * params.m_bw * params.b_host_peak_gbps * 1e9)
                if total_bytes else 0.0)
    compute_s = (float(flops) / (params.f_nmc_gflops * 1e9)
                 if flops and params.f_nmc_gflops else 0.0)
    return params.t_launch_ms + max(memory_s, compute_s) * 1e3


def boundary_params(baseline: roofline.Baseline) -> ModelParams:
    """The parameter point at which the model *is* the M5 roofline (collapse test)."""
    return ModelParams(m_bw=1.0, t_launch_us=baseline.t_dispatch_min_ms * 1e3, alpha=1.0,
                       b_host_peak_gbps=baseline.b_gpu_peak_gbps,
                       f_nmc_gflops=baseline.f_gpu_peak_gflops)


def alpha_for(op: str, *, calibrated_ratio: float | None = None) -> float:
    """Coalesced ops are not penalised; irregular ops take the anchor of the range.

    ``calibrated_ratio`` is the measured random-read/sequential-read effective-bandwidth
    ratio on this machine. When it is available the irregular alpha defaults to it (it is
    the closest measured analogue); otherwise the middle of the stated range (0.5) is used
    and the row records that no anchor was available.
    """
    if op in COALESCED:
        return 1.0
    if calibrated_ratio is not None and 0.0 < calibrated_ratio <= 1.0:
        return float(calibrated_ratio)
    return 0.5


# ---------------------------------------------------------------------------
# Measured inputs
# ---------------------------------------------------------------------------
@dataclass
class Series:
    """One measured time series: ``times[i]`` at ``sizes[i]`` bytes."""

    key: str
    op: str
    sizes: list[float]
    times: list[float]
    selectivities: list[float]
    experiment_ids: list[str]
    tokens: list[int] = field(default_factory=list)
    #: fp16 decode path for CPU series ("" for GPU series).
    conv: str = ""
    #: Measured effective bandwidth (GB/s) per point: useful_bytes / elapsed, as reported by
    #: the tool. Never recomputed from the pool size - gather/compact touch a fraction of it.
    rates: list[float] = field(default_factory=list)
    #: Device-side bandwidth (GB/s) per point, when the device can time a dispatch.
    kernel_rates: list[float] = field(default_factory=list)

    def fit(self) -> "Line | None":
        return fit_line(self.sizes, self.times)


@dataclass(frozen=True)
class Line:
    slope_ms_per_byte: float
    intercept_ms: float
    n: int
    r2: float

    def at(self, x: float) -> float:
        return self.intercept_ms + self.slope_ms_per_byte * x


def fit_line(xs: Sequence[float], ys: Sequence[float]) -> Line | None:
    """Ordinary least squares. Returns None when it is not defined."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pairs) < 2:
        return None
    n = len(pairs)
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for _, y in pairs)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in pairs)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return Line(slope_ms_per_byte=slope, intercept_ms=intercept, n=n, r2=r2)


def kv_selected_blocks(kv_metadata: dict) -> int:
    """Selected blocks from a ``metadata.kv`` block (nested under ``selection``)."""
    selection = kv_metadata.get("selection", {}) if isinstance(kv_metadata, dict) else {}
    if isinstance(selection, dict) and selection.get("selected_blocks") is not None:
        return int(selection.get("selected_blocks") or 0)
    return int(kv_metadata.get("selected_blocks", 0) or 0)


def kv_selectivity(kv_metadata: dict, places: int = 2) -> float:
    """Selectivity as selected/blocks, bucketed so one sweep forms one series.

    ``selected_blocks = round(selectivity * blocks)`` makes the *achieved* fraction depend
    on the block count (0.0498 at 256 tokens, 0.0508 at 4096), so an unrounded value would
    put every working set in its own series and no break-even could ever be fitted. The
    bucket (2 decimals by default) is the requested fraction; the exact achieved value is
    still in ``metadata.kv.selection.selected_blocks`` for anyone who needs it.
    """
    geometry = kv_metadata.get("geometry", {}) if isinstance(kv_metadata, dict) else {}
    blocks = max(1.0, float(geometry.get("blocks", 1) or 1))
    return round(kv_selected_blocks(kv_metadata) / blocks, places)


def is_contended(experiment: Experiment) -> bool:
    """True for a run that is part of a contention condition set (M6)."""
    return bool(experiment.metadata.get("contention"))


def kv_series(experiments: Iterable[Experiment], *, backend: str,
              memory_mode: str | None = None,
              contended: bool = False) -> dict[str, Series]:
    """Measured KV time series per operation for one backend (and memory mode).

    Contended runs (M6) are excluded by default: a time measured while another engine was
    streaming is not a point on the isolated curve, and mixing the two would turn a
    contention effect into a slope.
    """
    grouped: dict[tuple[str, float, str], Series] = {}
    for experiment in experiments:
        kv = experiment.kv
        if not kv or experiment.backend != backend:
            continue
        if is_contended(experiment) != contended:
            continue
        if memory_mode is not None:
            mode = str(experiment.metadata.get("gpu", {}).get("memory_mode", ""))
            if mode != memory_mode:
                continue
        op = str(kv.get("op", ""))
        # The decode path is part of the identity: f16c and scalar are different kernels and
        # must never be drawn as one line (M4 measured them separately on purpose).
        conv = str(kv.get("fp16_conv", "")) if backend == "cpu" else ""
        geometry = kv.get("geometry", {})
        pool = float(geometry.get("pool_bytes", 0) or 0)
        rows = experiment.measured()
        if rows.empty or pool <= 0:
            continue
        times = rows[rows["metric"] == "elapsed_ms"]["value"].tolist()
        if not times:
            continue
        median = float(pd.Series(times).median())
        rates = rows[rows["metric"] == "effective_bandwidth_gbps"]["value"].tolist()
        kernel_rates = rows[rows["metric"] == "kernel_bandwidth_gbps"]["value"].tolist()
        selectivity = kv_selectivity(kv)
        entry = grouped.setdefault(
            (op, selectivity, conv),
            Series(key="", op=op, sizes=[], times=[], selectivities=[], experiment_ids=[],
                   conv=conv))
        entry.sizes.append(pool)
        entry.times.append(median)
        entry.selectivities.append(selectivity)
        entry.experiment_ids.append(experiment.experiment_id)
        entry.tokens.append(int(geometry.get("tokens", 0) or 0))
        entry.rates.append(float(pd.Series(rates).median()) if rates else float("nan"))
        entry.kernel_rates.append(
            float(pd.Series(kernel_rates).median()) if kernel_rates else float("nan"))
    out: dict[str, Series] = {}
    for (op, sel, conv), series in grouped.items():
        pairs = sorted(zip(series.sizes, series.times, series.experiment_ids, series.tokens,
                           series.rates, series.kernel_rates))
        series.sizes = [p[0] for p in pairs]
        series.times = [p[1] for p in pairs]
        series.experiment_ids = [p[2] for p in pairs]
        series.tokens = [p[3] for p in pairs]
        series.rates = [p[4] for p in pairs]
        series.kernel_rates = [p[5] for p in pairs]
        suffix = f"-{conv}" if conv else ""
        series.key = (f"{backend}-{memory_mode or 'host'}-{SHORT.get(op, op)}-sel{sel:g}{suffix}")
        out[series.key] = series
    return out


def selectivity_curve(experiments: Iterable[Experiment], *, backend: str, op: str,
                      tokens: int, memory_mode: str | None = None) -> dict[float, float]:
    """Measured median time at one token count, keyed by selectivity."""
    out: dict[float, float] = {}
    for experiment in experiments:
        kv = experiment.kv
        if not kv or experiment.backend != backend or str(kv.get("op", "")) != op:
            continue
        if is_contended(experiment):
            continue
        if memory_mode is not None:
            mode = str(experiment.metadata.get("gpu", {}).get("memory_mode", ""))
            if mode != memory_mode:
                continue
        geometry = kv.get("geometry", {})
        if int(geometry.get("tokens", 0) or 0) != int(tokens):
            continue
        selectivity = kv_selectivity(kv)
        rows = experiment.measured()
        times = rows[rows["metric"] == "elapsed_ms"]["value"].tolist()
        if times:
            out[selectivity] = float(pd.Series(times).median())
    return out


def paired_selectivity_tokens(experiments: Iterable[Experiment], *, backend: str,
                              op: str) -> int | None:
    """Smallest token count measured at two or more selectivities (for rho*)."""
    counts: dict[int, set[float]] = {}
    for experiment in experiments:
        kv = experiment.kv
        if not kv or experiment.backend != backend or str(kv.get("op", "")) != op:
            continue
        if is_contended(experiment):
            continue
        geometry = kv.get("geometry", {})
        tokens = int(geometry.get("tokens", 0) or 0)
        if tokens <= 0:
            continue
        counts.setdefault(tokens, set()).add(kv_selectivity(kv))
    usable = [tokens for tokens, sels in counts.items() if len(sels) >= 2]
    return min(usable) if usable else None


def measured_stream_peak(experiments: Iterable[Experiment], workload: str) -> float:
    """Best measured effective bandwidth of a memory workload, across every run present."""
    best = 0.0
    for experiment in experiments:
        if experiment.workload != workload:
            continue
        values = experiment.values("effective_bandwidth_gbps")
        if values:
            best = max(best, float(pd.Series(values).median()))
    return best


@dataclass
class Calibration:
    """Everything measured that the model is allowed to use."""

    b_host_peak_gbps: float
    b_host_peak_source: str
    random_over_sequential: float | None
    baseline: roofline.Baseline | None
    unavailable: str = ""

    @property
    def f_gpu_peak_gflops(self) -> float | None:
        return None if self.baseline is None else self.baseline.f_gpu_peak_gflops


def calibrate(experiments: Sequence[Experiment], baseline: roofline.Baseline | None) -> Calibration:
    seq = measured_stream_peak(experiments, "sequential_read")
    rnd = measured_stream_peak(experiments, "random_read")
    if seq > 0.0:
        peak, source = seq, "measured CPU sequential-read peak (effective GB/s)"
    elif baseline is not None and baseline.b_gpu_peak_gbps > 0.0:
        peak = baseline.b_gpu_peak_gbps
        source = ("no CPU streaming run in the dataset: fell back to the measured "
                  "B_gpu_peak (recorded as such, never assumed equal)")
    else:
        peak, source = 0.0, "unavailable: no CPU streaming run and no GPU baseline"
    ratio = (rnd / seq) if (seq > 0.0 and rnd > 0.0) else None
    return Calibration(b_host_peak_gbps=peak, b_host_peak_source=source,
                       random_over_sequential=ratio, baseline=baseline,
                       unavailable="" if peak > 0.0 else "B_host_peak unavailable")


def load_baseline_from_dataset(root: str | Path) -> roofline.Baseline | None:
    """Newest usable ``gpu_baseline.json`` under ``root`` (written by gpu_baseline.sh).

    A dataset may contain more than one (a baseline re-measured mid-campaign, or a nested
    copy from an earlier run); picking the *newest* by its recorded ``measured_at`` is
    deterministic, and an older file can never silently shadow a newer calibration.
    """
    candidates: list[tuple[str, roofline.Baseline]] = []
    for path in sorted(Path(root).rglob("gpu_baseline.json")):
        try:
            baseline = roofline.load_baseline(path)
        except (OSError, ValueError, KeyError):
            continue
        if baseline.available:
            candidates.append((baseline.measured_at, baseline))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], ))
    return candidates[-1][1]


# ---------------------------------------------------------------------------
# Model evaluation, edge/boundary cases and break-even
# ---------------------------------------------------------------------------
def model_line(op: str, gen_at_one_byte: Geometry, selectivity: float, params: ModelParams,
               tokens: int) -> Line | None:
    """The model's (intercept, slope) in pool bytes at a fixed selectivity/structure.

    ``Geometry`` scales linearly with tokens (block padding aside), and the traffic
    definitions are linear in the pool, so two evaluations determine the line exactly.
    """
    small = Geometry(tokens=max(1, tokens // 2), layers=gen_at_one_byte.layers,
                     kv_heads=gen_at_one_byte.kv_heads, head_dim=gen_at_one_byte.head_dim,
                     block_tokens=gen_at_one_byte.block_tokens,
                     element_bytes=gen_at_one_byte.element_bytes)
    large = Geometry(tokens=tokens, layers=gen_at_one_byte.layers,
                     kv_heads=gen_at_one_byte.kv_heads, head_dim=gen_at_one_byte.head_dim,
                     block_tokens=gen_at_one_byte.block_tokens,
                     element_bytes=gen_at_one_byte.element_bytes)
    _, total_small, flops_small = traffic(op, small, selectivity)
    _, total_large, flops_large = traffic(op, large, selectivity)
    t_small = t_nmc_ms(total_small, flops_small, params)
    t_large = t_nmc_ms(total_large, flops_large, params)
    dx = float(large.pool_bytes - small.pool_bytes)
    if dx <= 0:
        return None
    slope = (t_large - t_small) / dx
    return Line(slope_ms_per_byte=slope, intercept_ms=t_small - slope * small.pool_bytes,
                n=2, r2=1.0)


def breakeven_x(model: Line, empirical: Line, *, lower: float, upper: float) -> float | None:
    """Exact crossing of two straight lines, or None when they do not cross in range."""
    denom = model.slope_ms_per_byte - empirical.slope_ms_per_byte
    if abs(denom) < 1e-18:
        return None
    x = (empirical.intercept_ms - model.intercept_ms) / denom
    if not math.isfinite(x) or x <= lower or x > upper:
        return None
    return x


def roofline_series(baseline: roofline.Baseline, op: str, gen: Geometry,
                    selectivity: float, tokens: Sequence[int]) -> list[tuple[float, float]]:
    """(pool_bytes, T_roofline_total_ms) on a token grid, for the GPU floor."""
    if baseline is None or not baseline.available:
        return []
    points = []
    for count in tokens:
        geometry = Geometry(tokens=int(count), layers=gen.layers, kv_heads=gen.kv_heads,
                            head_dim=gen.head_dim, block_tokens=gen.block_tokens,
                            element_bytes=gen.element_bytes)
        _, total, flops = traffic(op, geometry, selectivity)
        _, t_total = roofline.t_roofline_ms(0.0, baseline=baseline, flops=flops,
                                            total_bytes=total)
        points.append((float(geometry.pool_bytes), float(t_total)))
    return points


def default_token_grid(experiments: Sequence[Experiment]) -> list[int]:
    """Token counts actually measured in the dataset, else the documented 256..65536 grid."""
    seen = set()
    for experiment in experiments:
        kv = experiment.kv
        if kv:
            tokens = int(kv.get("geometry", {}).get("tokens", 0) or 0)
            if tokens > 0:
                seen.add(tokens)
    return sorted(seen) if seen else [256, 1024, 4096, 16384, 32768, 65536]


@dataclass
class Grid:
    """The parameter grid actually evaluated, with the reasons for anything missing."""

    m_bw: tuple[float, ...] = M_BW_GRID
    t_launch_us: tuple[float, ...] = T_LAUNCH_US_GRID
    alpha_irregular: tuple[float, ...] = ALPHA_GRID
    f_nmc_fractions: tuple[float, ...] = F_NMC_FRACTIONS


def _f_nmc_values(calibration: Calibration, grid: Grid) -> list[tuple[float | None, str]]:
    peak = calibration.f_gpu_peak_gflops
    if peak is None:
        return [(None, "F_gpu_peak not calibrated: compute term unavailable, memory term only")]
    return [(peak * fraction, f"{fraction:g} x F_gpu_peak")
            for fraction in grid.f_nmc_fractions]


def modeled_nmc_table(experiments: Sequence[Experiment], calibration: Calibration,
                      baseline: roofline.Baseline | None, grid: Grid | None = None,
                      template: Geometry | None = None) -> pd.DataFrame:
    """Per-op, per-parameter, per-token Modeled NMC time and speedup against the host.

    The "best host" measured time is ``min(T_cpu, T_gpu_zero_copy)`` on the same token
    grid (linear interpolation of the measured series; NaN where a series is missing, and
    the row then says which side was unavailable instead of guessing).
    """
    grid = grid or Grid()
    template = template or Geometry()
    cpu = kv_series(experiments, backend="cpu")
    gpu_zc = kv_series(experiments, backend="vulkan", memory_mode="zero-copy")
    tokens = default_token_grid(experiments)
    rows: list[dict] = []
    host_unavailable = ("" if calibration.b_host_peak_gbps > 0 else
                        f"{LABEL} unavailable: {calibration.b_host_peak_source}")
    if host_unavailable:
        return pd.DataFrame([{"Modeled NMC unavailable": host_unavailable,
                              "Modeled NMC B_host_peak source": calibration.b_host_peak_source}])

    by_op_cpu = {series.op: series for series in cpu.values()}
    by_op_gpu = {series.op: series for series in gpu_zc.values()}

    for op in OPS:
        alpha_irregular = (calibration.random_over_sequential
                           if calibration.random_over_sequential is not None else 0.5)
        alphas = {1.0} if op in COALESCED else set(grid.alpha_irregular) | {round(alpha_irregular, 6)}
        for count in tokens:
            geometry = Geometry(tokens=int(count), layers=template.layers,
                                kv_heads=template.kv_heads, head_dim=template.head_dim,
                                block_tokens=template.block_tokens,
                                element_bytes=template.element_bytes)
            for selectivity in (0.01, 0.05, 0.10, 0.25, 0.50):
                useful, total, flops = traffic(op, geometry, selectivity)
                cpu_series = by_op_cpu.get(op)
                gpu_series = by_op_gpu.get(op)
                host_cpu = (interpolate(cpu_series, geometry.pool_bytes)
                            if cpu_series is not None else float("nan"))
                host_gpu = (interpolate(gpu_series, geometry.pool_bytes)
                            if gpu_series is not None else float("nan"))
                host_best = min([t for t in (host_cpu, host_gpu) if not math.isnan(t)],
                                default=float("nan"))
                for alpha in sorted(alphas):
                    for m_bw in grid.m_bw:
                        for launch_us in grid.t_launch_us:
                            for f_nmc, f_basis in _f_nmc_values(calibration, grid):
                                params = ModelParams(
                                    m_bw=m_bw, t_launch_us=launch_us, alpha=alpha,
                                    b_host_peak_gbps=calibration.b_host_peak_gbps,
                                    f_nmc_gflops=f_nmc)
                                t_model = t_nmc_ms(total, flops, params)
                                rows.append({
                                    "op": op,
                                    "Modeled NMC op": SHORT.get(op, op),
                                    "tokens": int(count),
                                    "selectivity": selectivity,
                                    "pool_bytes": geometry.pool_bytes,
                                    "Modeled NMC m_bw": m_bw,
                                    "Modeled NMC T_launch_us": launch_us,
                                    "Modeled NMC alpha": alpha,
                                    "Modeled NMC F_nmc basis": f_basis,
                                    "Modeled NMC total_bytes": total,
                                    "Modeled NMC flops": flops,
                                    "Modeled NMC time (ms)": t_model,
                                    "Modeled NMC bandwidth term (ms)": (
                                        t_model - params.t_launch_ms
                                        if f_nmc is None or flops == 0 else float("nan")),
                                    "Modeled NMC effective rate (GB/s)": (
                                        total / t_model / 1e6 if t_model > 0 else float("nan")),
                                    "measured best-host time (ms)": host_best,
                                    "measured cpu time (ms)": host_cpu,
                                    "measured gpu zero-copy time (ms)": host_gpu,
                                    "Modeled NMC speedup vs best host": (
                                        host_best / t_model
                                        if host_best and not math.isnan(host_best) else float("nan")),
                                    "Modeled NMC B_host_peak source": calibration.b_host_peak_source,
                                })
    return pd.DataFrame(rows)


def interpolate(series: Series, size: float) -> float:
    """Linear interpolation of a measured series in log2(size); NaN outside its range."""
    if not series.sizes:
        return float("nan")
    pairs = sorted(zip(series.sizes, series.times))
    if size < pairs[0][0] or size > pairs[-1][0]:
        return float("nan")
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        if x0 <= size <= x1:
            if x1 == x0:
                return y0
            frac = (math.log2(size) - math.log2(x0)) / (math.log2(x1) - math.log2(x0))
            return y0 + frac * (y1 - y0)
    return pairs[-1][1]


def breakeven_table(experiments: Sequence[Experiment], calibration: Calibration,
                    baseline: roofline.Baseline | None, grid: Grid | None = None,
                    template: Geometry | None = None) -> pd.DataFrame:
    """Crossovers: Modeled NMC vs each empirical/roofline reference, plus rho*.

    S* is solved analytically from the two straight lines (model vs fitted measurement),
    in pool bytes and in tokens. ``rho*`` is the selectivity at which the model crosses
    the measured host time at a fixed working set.
    """
    grid = grid or Grid()
    template = template or Geometry()
    cpu = {s.op: s for s in kv_series(experiments, backend="cpu").values()}
    gpu_zc = {s.op: s for s in kv_series(experiments, backend="vulkan", memory_mode="zero-copy").values()}
    gpu_st = {s.op: s for s in kv_series(experiments, backend="vulkan", memory_mode="staged").values()}
    tokens = default_token_grid(experiments)
    rows: list[dict] = []
    if calibration.b_host_peak_gbps <= 0:
        return pd.DataFrame([{"Modeled NMC unavailable": calibration.b_host_peak_source}])

    for op in OPS:
        alpha_anchor = (calibration.random_over_sequential
                        if calibration.random_over_sequential is not None else 0.5)
        alphas = {1.0} if op in COALESCED else set(grid.alpha_irregular) | {round(alpha_anchor, 6)}
        reference: dict[str, Series] = {}
        if op in cpu:
            reference["empirical cpu"] = cpu[op]
        if op in gpu_zc:
            reference["empirical gpu zero-copy"] = gpu_zc[op]
        if op in gpu_st:
            reference["empirical gpu staged"] = gpu_st[op]
        if baseline is not None and baseline.available:
            points = roofline_series(baseline, op, template, 0.05, tokens)
            if points:
                reference["gpu roofline"] = Series(
                    key="roofline", op=op, sizes=[p[0] for p in points],
                    times=[p[1] for p in points], selectivities=[0.05], experiment_ids=[])
        if "empirical cpu" in reference and "empirical gpu zero-copy" in reference:
            best = Series(key="best-host", op=op, sizes=[], times=[], selectivities=[],
                          experiment_ids=[])
            for size_cpu, time_cpu in zip(cpu[op].sizes, cpu[op].times):
                time_gpu = interpolate(gpu_zc[op], size_cpu)
                best.sizes.append(size_cpu)
                best.times.append(min(time_cpu, time_gpu) if time_gpu > 0 else time_cpu)
            reference["best empirical host"] = best

        for name, series in reference.items():
            fit = series.fit()
            for alpha in sorted(alphas):
                for m_bw in grid.m_bw:
                    for launch_us in grid.t_launch_us:
                        params = ModelParams(m_bw=m_bw, t_launch_us=launch_us, alpha=alpha,
                                             b_host_peak_gbps=calibration.b_host_peak_gbps,
                                             f_nmc_gflops=None)
                        line = model_line(op, template, 0.05, params, max(tokens))
                        cross = (breakeven_x(line, fit, lower=1.0,
                                             upper=float(max(tokens) * 64))
                                 if (line is not None and fit is not None) else None)
                        rows.append({
                            "op": op,
                            "Modeled NMC op": SHORT.get(op, op),
                            "reference": name,
                            "Modeled NMC m_bw": m_bw,
                            "Modeled NMC T_launch_us": launch_us,
                            "Modeled NMC alpha": alpha,
                            "reference fit R^2": fit.r2 if fit else float("nan"),
                            "reference points": fit.n if fit else 0,
                            "Modeled NMC break-even pool (MiB)": (
                                cross / (1024.0 * 1024.0) if cross else float("nan")),
                            "Modeled NMC break-even tokens": (
                                cross / template.pool_bytes * template.tokens if cross else float("nan")),
                            "Modeled NMC break-even selectivity": _rho_star(
                                op, template, params, experiments, name),
                            "Modeled NMC B_host_peak source": calibration.b_host_peak_source,
                        })
    return pd.DataFrame(rows)


def _rho_star(op: str, template: Geometry, params: ModelParams,
              experiments: Sequence[Experiment], reference: str) -> float:
    """Selectivity at which the model crosses the measured host, at a fixed size.

    Needs the same operation measured at two or more selectivities at one token count;
    when the dataset does not contain that pair the column stays NaN (never guessed).
    """
    backend = "cpu" if reference == "empirical cpu" else "vulkan"
    memory_mode = None
    if reference == "empirical gpu staged":
        memory_mode = "staged"
    elif reference in ("empirical gpu zero-copy", "best empirical host"):
        memory_mode = "zero-copy" if reference == "empirical gpu zero-copy" else None
        if reference == "best empirical host":
            backend = "cpu"
    tokens = paired_selectivity_tokens(experiments, backend=backend, op=op)
    if tokens is None:
        return float("nan")
    curve = selectivity_curve(experiments, backend=backend, op=op, tokens=tokens,
                              memory_mode=memory_mode)
    if len(curve) < 2:
        return float("nan")
    sels = sorted(curve)
    low, high = sels[0], sels[-1]
    if high <= low:
        return float("nan")
    geometry = Geometry(tokens=int(tokens), layers=template.layers,
                        kv_heads=template.kv_heads, head_dim=template.head_dim,
                        block_tokens=template.block_tokens,
                        element_bytes=template.element_bytes)
    return rho_star(op, geometry, params, curve[low], curve[high], low, high)


def fit_against_selectivity(op: str, gen: Geometry, series: Series,
                            params: ModelParams) -> tuple[float, float] | None:
    """Model time as a linear function of selectivity at a fixed working set.

    Returns (intercept, slope) in ms per unit selectivity, or None when the op's traffic
    does not depend on the selection (then there is no rho* to find).
    """
    _, total_low, flops_low = traffic(op, gen, 0.01)
    _, total_high, flops_high = traffic(op, gen, 0.50)
    if abs(total_high - total_low) < 1e-9 and abs(flops_high - flops_low) < 1e-9:
        return None
    t_low = t_nmc_ms(total_low, flops_low, params)
    t_high = t_nmc_ms(total_high, flops_high, params)
    slope = (t_high - t_low) / (0.50 - 0.01)
    return t_low - slope * 0.01, slope


def rho_star(op: str, gen: Geometry, params: ModelParams,
             host_time_ms: float, host_time_high_ms: float,
             selectivity_low: float = 0.01, selectivity_high: float = 0.50) -> float:
    """Closed-form rho* against a measured pair (host time at two selectivities)."""
    fitted = fit_against_selectivity(op, gen, Series(key="", op=op, sizes=[], times=[],
                                                     selectivities=[], experiment_ids=[]),
                                     params)
    if fitted is None:
        return float("nan")
    model_intercept, model_slope = fitted
    if not (math.isfinite(host_time_ms) and math.isfinite(host_time_high_ms)):
        return float("nan")
    host_slope = ((host_time_high_ms - host_time_ms) /
                  (selectivity_high - selectivity_low))
    host_intercept = host_time_ms - host_slope * selectivity_low
    denom = model_slope - host_slope
    if abs(denom) < 1e-18:
        return float("nan")
    rho = (host_intercept - model_intercept) / denom
    if not math.isfinite(rho) or rho <= 0.0 or rho > 1.0:
        return float("nan")
    return float(rho)


# ---------------------------------------------------------------------------
# Contention (M6) view
# ---------------------------------------------------------------------------
def contention_table(root: str | Path) -> pd.DataFrame:
    """Per-quarter slowdowns and break-even shift from the M6 ``contention.json`` files."""
    rows: list[dict] = []
    for path in sorted(Path(root).rglob("contention.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        kv = payload.get("kv_primary")
        if not kv:
            continue
        ratios = payload.get("ratios") or []
        scenario = payload.get("scenario", {}).get("label", path.parent.name)
        for ratio in ratios:
            clock = ratio.get("clock_accounting", {})
            roles = ratio.get("roles", {})
            rows.append({
                "scenario": scenario,
                "op": kv.get("op", ""),
                "Modeled NMC op": SHORT.get(str(kv.get("op", "")), str(kv.get("op", ""))),
                "kv backend": kv.get("backend", ""),
                "primary stream": roles.get("stream", ""),
                "tokens": kv.get("tokens", 0),
                "selectivity": kv.get("selectivity", 0.0),
                "set": ratio.get("set", 0),
                "primary baseline": roles.get("baseline", float("nan")),
                "primary concurrent": roles.get("concurrent", float("nan")),
                "primary slowdown": ratio.get("roles", {}).get("slowdown", float("nan")),
                "secondary slowdown": roles.get("secondary_slowdown", float("nan")),
                "clock_expected_slowdown": clock.get("clock_expected_slowdown", float("nan")),
                "unexplained_slowdown": clock.get("unexplained_slowdown", float("nan")),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tables on disk
# ---------------------------------------------------------------------------
def write_tables(root: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Writes every Modeled NMC table for a dataset directory. Returns {name: path}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(root)
    experiments = dataset.experiments
    baseline = load_baseline_from_dataset(root)
    calibration = calibrate(experiments, baseline)
    written: dict[str, Path] = {}

    def write(frame: pd.DataFrame, name: str) -> None:
        path = out / name
        frame.to_csv(path, index=False)
        written[name] = path

    write(modeled_nmc_table(experiments, calibration, baseline), "modeled_nmc_times.csv")
    write(breakeven_table(experiments, calibration, baseline), "modeled_nmc_breakeven.csv")
    contention = contention_table(root)
    if not contention.empty:
        write(contention, "modeled_nmc_contention.csv")

    calibration_row = pd.DataFrame([{
        "Modeled NMC B_host_peak (GB/s)": calibration.b_host_peak_gbps,
        "Modeled NMC B_host_peak source": calibration.b_host_peak_source,
        "Modeled NMC random/sequential anchor": (calibration.random_over_sequential
                                                 if calibration.random_over_sequential is not None
                                                 else float("nan")),
        "Modeled NMC B_gpu_peak (GB/s)": (baseline.b_gpu_peak_gbps if baseline else float("nan")),
        "Modeled NMC T_dispatch_min (ms)": (baseline.t_dispatch_min_ms if baseline else float("nan")),
        "Modeled NMC F_gpu_peak (GFLOP/s)": (calibration.f_gpu_peak_gflops
                                             if calibration.f_gpu_peak_gflops is not None
                                             else float("nan")),
        "Modeled NMC note": calibration.unavailable
        or "model parameters are assumptions; the calibration values are measured",
    }])
    write(calibration_row, "modeled_nmc_calibration.csv")
    return written
