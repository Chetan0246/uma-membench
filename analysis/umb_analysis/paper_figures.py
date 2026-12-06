"""Publication figures for the IEEE CAL letter (M7).

Four vector PDFs, sized for the IEEE two-column layout:

* ``fig1_op_taxonomy_efficiency``  7.16 in wide (double column)
* ``fig2_cpu_vs_gpu_breakeven``    3.5 in wide (single column)
* ``fig3_uma_contention_shift``    3.5 in wide (single column)
* ``fig4_nmc_breakeven_regions``   7.16 in wide (double column)

Rules enforced here:

* A figure is produced **only** from measured data (plus the *labelled* Modeled NMC
  model in fig4); otherwise it is reported as skipped with the reason, never drawn from
  invented points.
* Fonts are >= 8 pt, the palette is colourblind-safe (Okabe-Ito), and every axis carries
  its unit.
* Both a `.pdf` (vector, for the paper) and a `.png` preview are written.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import nmc_model as nmc  # noqa: E402
from . import roofline  # noqa: E402
from .figures import FigureResult  # noqa: E402
from .loader import Experiment, load_dataset  # noqa: E402

#: Okabe-Ito colourblind-safe palette.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

SINGLE_COLUMN_IN = 3.5
DOUBLE_COLUMN_IN = 7.16
MIN_FONT_PT = 8.0

OPS = nmc.OPS
SHORT = nmc.SHORT
OP_COLOURS = {
    "full_block_scan": OKABE_ITO["blue"],
    "block_scoring": OKABE_ITO["vermillion"],
    "topk_selection": OKABE_ITO["purple"],
    "gather_blocks": OKABE_ITO["green"],
    "copy_compact": OKABE_ITO["orange"],
    "quant_dequant": OKABE_ITO["sky"],
    "metadata_traversal": OKABE_ITO["black"],
}


def _style() -> None:
    """8 pt everywhere, thin lines, no clipping."""
    plt.rcParams.update({
        "font.size": MIN_FONT_PT,
        "axes.labelsize": MIN_FONT_PT,
        "axes.titlesize": MIN_FONT_PT,
        "legend.fontsize": MIN_FONT_PT,
        "xtick.labelsize": MIN_FONT_PT,
        "ytick.labelsize": MIN_FONT_PT,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "legend.frameon": False,
        # The PDF must keep its declared column width, so nothing is trimmed: tight_layout
        # and the reserved legend band keep every artist inside the canvas instead.
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        "pdf.fonttype": 42,
    })


def _text_overflow(fig, tolerance: float = 0.004) -> list[str]:
    """Text artists that fall outside the canvas (a clipped label is a figure defect)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    outside: list[str] = []
    artists = list(fig.texts)
    for legend in fig.legends:
        artists += list(legend.get_texts())
    for axes in fig.axes:
        artists += [axes.title, axes.xaxis.label, axes.yaxis.label]
        legend = axes.get_legend()
        if legend is not None:
            artists += list(legend.get_texts())
    for artist in artists:
        if artist is None or not artist.get_visible():
            continue
        label = artist.get_text().strip()
        if not label:
            continue
        box = artist.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inverse.transform([[box.x0, box.y0], [box.x1, box.y1]])
        if x0 < -tolerance or y0 < -tolerance or x1 > 1 + tolerance or y1 > 1 + tolerance:
            outside.append(f"{label!r} at x={x0:.3f}..{x1:.3f}, y={y0:.3f}..{y1:.3f}")
    return outside


def _save(fig, out_dir: Path, name: str, dpi: int) -> tuple[Path, Path]:
    """Saves the vector PDF and the PNG preview, refusing to ship clipped text."""
    out_dir.mkdir(parents=True, exist_ok=True)
    overflow = _text_overflow(fig)
    if overflow:
        plt.close(fig)
        raise ValueError("clipped text: " + "; ".join(overflow[:4]))
    pdf_path = out_dir / f"{name}.pdf"
    png_path = out_dir / f"{name}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    return pdf_path, png_path


def _skipped(key: str, title: str, reason: str) -> FigureResult:
    return FigureResult(key=key, title=title, status="skipped", reason=reason)


@dataclass
class PaperInputs:
    """Everything the four figures are allowed to read."""

    experiments: list[Experiment]
    baseline: roofline.Baseline | None
    calibration: nmc.Calibration
    root: Path
    notes: list[str] = field(default_factory=list)

    def cpu_series(self) -> dict[str, nmc.Series]:
        return nmc.kv_series(self.experiments, backend="cpu")

    def gpu_series(self, mode: str) -> dict[str, nmc.Series]:
        return nmc.kv_series(self.experiments, backend="vulkan", memory_mode=mode)


def load_inputs(root: str | Path, include_synthetic: bool = False) -> PaperInputs:
    """Reads the dataset (synthetic experiments are excluded unless explicitly allowed)."""
    dataset = load_dataset(root, include_synthetic=include_synthetic)
    baseline = nmc.load_baseline_from_dataset(root)
    calibration = nmc.calibrate(dataset.experiments, baseline)
    notes: list[str] = []
    if baseline is None:
        notes.append("no gpu_baseline.json in the dataset: GPU roofline floor unavailable")
    elif not baseline.available:
        notes.append(f"GPU baseline unusable: {baseline.unavailable_reason}")
    if calibration.b_host_peak_gbps <= 0.0:
        notes.append(f"B_host_peak unavailable: {calibration.b_host_peak_source}")
    return PaperInputs(experiments=dataset.experiments, baseline=baseline,
                       calibration=calibration, root=Path(root), notes=notes)


# ---------------------------------------------------------------------------
# Figure 1: operation taxonomy and efficiency
# ---------------------------------------------------------------------------
def fig1_op_taxonomy(inputs: PaperInputs, out_dir: Path, dpi: int = 300) -> FigureResult:
    key = "fig1_op_taxonomy_efficiency"
    title = ("Fig. 1. KV operation taxonomy: latency and effective bandwidth vs working set "
             "(CPU F16C vs scalar, iGPU zero-copy vs staged, roofline, dispatch knee)")
    _style()
    cpu = inputs.cpu_series()
    zc = inputs.gpu_series("zero-copy")
    staged = inputs.gpu_series("staged")
    # One line per operation: the smallest selectivity measured, F16C preferred over scalar.
    chosen: dict[str, nmc.Series] = {}
    scalar_of: dict[str, nmc.Series] = {}
    for series in cpu.values():
        if len(set(series.tokens)) < 2:
            continue
        current = chosen.get(series.op)
        if series.conv == "scalar":
            scalar_of.setdefault(series.op, series)
            continue
        if current is None or len(series.tokens) > len(current.tokens):
            chosen[series.op] = series
    multi = [s for s in list(cpu.values()) + list(zc.values()) + list(staged.values())
             if len(set(s.tokens)) >= 2]
    if not chosen and not multi:
        return _skipped(key, title, "no KV series with >= 2 measured working sets")

    fig, (ax_lat, ax_bw) = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_IN, 2.8),
                                        layout="constrained")
    plotted = 0

    for op in OPS:
        series = chosen.get(op)
        if series is None:
            continue
        ax_lat.plot(list(series.tokens), series.times, marker="o",
                    color=OP_COLOURS[op], label=SHORT[op])
        plotted += 1
        if op in scalar_of:
            scalar = scalar_of[op]
            ax_lat.plot(scalar.tokens, scalar.times, marker="s", linestyle="--",
                        color=OP_COLOURS[op], alpha=0.8)
    ax_lat.set_xscale("log", base=2)
    ax_lat.set_yscale("log")
    ax_lat.set_xlabel("tokens per layer (log$_2$)")
    ax_lat.set_ylabel("median time per pass (ms)")
    ax_lat.set_title("(a) CPU KV operations (dashed: scalar FP16 decode)")
    ax_lat.grid(True, which="major", alpha=0.3)


    # A bandwidth is only meaningful for a memory walk: top-k is a single ranking and
    # metadata traversal touches 16 B per block, so both are reported as latency in (a).
    bandwidth_ops = [op for op in OPS if op not in ("topk_selection", "metadata_traversal")]
    for op in bandwidth_ops:
        series = chosen.get(op)
        if series is None:
            continue
        ax_bw.plot([s / 2**20 for s in series.sizes], series.rates, marker="o",
                   color=OP_COLOURS[op], label=f"{SHORT[op]} (cpu)")
        plotted += 1
    for series_set, style, label in ((zc, "-", "igpu zc"), (staged, "--", "igpu staged")):
        for op in ("full_block_scan", "gather_blocks", "quant_dequant"):
            matches = [x for x in series_set.values() if x.op == op]
            if not matches:
                continue
            series = sorted(matches, key=lambda x: -len(x.tokens))[0]
            if len(series.rates) < 2:
                continue
            rates = (series.kernel_rates
                     if all(math.isfinite(r) and r > 0 for r in series.kernel_rates)
                     else series.rates)
            ax_bw.plot([s / 2**20 for s in series.sizes], rates, marker="s", linestyle=style,
                       color=OP_COLOURS[op], alpha=0.85,
                       label=f"{SHORT[op]} ({label})")
            plotted += 1
    if inputs.baseline is not None and inputs.baseline.available:
        ax_bw.axhline(inputs.baseline.b_gpu_peak_gbps, color=OKABE_ITO["grey"], linestyle=":",
                      label="B_gpu_peak")
        knee_bytes = (inputs.baseline.b_gpu_peak_gbps * 1e9
                      * inputs.baseline.t_dispatch_min_ms * 1e-3)
        ax_bw.axvline(knee_bytes / 2**20, color=OKABE_ITO["grey"], linestyle="--",
                      label=f"dispatch knee {knee_bytes / 2**20:.2f} MiB")
    ax_bw.set_xscale("log", base=2)
    ax_bw.set_yscale("log")
    ax_bw.set_xlabel("KV pool size (MiB, log$_2$)")
    ax_bw.set_ylabel("effective bandwidth (GB/s)")
    ax_bw.set_title("(b) efficiency vs the measured GPU roofline")
    ax_bw.grid(True, which="major", alpha=0.3)
    if plotted == 0:
        plt.close(fig)
        return _skipped(key, title, "no series has two or more measured working sets")

    # One shared legend under both panels: per-panel legends overlapped each other and the
    # data, and a reader needs the colour/style/marker key explained once.
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=OP_COLOURS[op], label=SHORT[op]) for op in OPS]
    handles += [
        Line2D([], [], color=OKABE_ITO["grey"], linestyle="--", label="scalar FP16 decode"),
        Line2D([], [], color="0.35", marker="o", linestyle="-", label="cpu"),
        Line2D([], [], color="0.35", marker="s", linestyle="-", label="igpu zero-copy"),
        Line2D([], [], color="0.35", marker="s", linestyle="--", label="igpu staged"),
        Line2D([], [], color=OKABE_ITO["grey"], linestyle=":", label="B_gpu_peak"),
        Line2D([], [], color=OKABE_ITO["grey"], linestyle="--", label="dispatch knee"),
    ]
    # "outside lower center" makes the constrained layout reserve the band, so the legend
    # can neither sit on the x labels nor be clipped.
    fig.legend(handles=handles, ncol=5, loc="outside lower center",
               handlelength=1.2, columnspacing=0.8, fontsize=MIN_FONT_PT)
    pdf_path, png_path = _save(fig, out_dir, key, dpi)
    used = [eid for series in list(cpu.values()) + list(zc.values()) + list(staged.values())
            for eid in series.experiment_ids]
    return FigureResult(key=key, title=title, path=pdf_path, status="ok",
                        reason=f"png preview: {png_path.name}", experiment_ids=used)


# ---------------------------------------------------------------------------
# Figure 2: CPU vs iGPU break-even phase diagram
# ---------------------------------------------------------------------------
def fig2_cpu_vs_gpu_breakeven(inputs: PaperInputs, out_dir: Path, dpi: int = 300) -> FigureResult:
    key = "fig2_cpu_vs_gpu_breakeven"
    title = ("Fig. 2. CPU-vs-iGPU break-even phase diagram (working set vs selectivity); "
             "zero-copy vs staged boundary shift")
    _style()
    cpu = inputs.cpu_series()
    zc = inputs.gpu_series("zero-copy")
    staged = inputs.gpu_series("staged")
    if not cpu or not zc:
        return _skipped(key, title, "needs both CPU and iGPU zero-copy KV series")

    by_op_cpu: dict[tuple[str, float], nmc.Series] = {(s.op, s.selectivities[0] if s.selectivities else 0.05): s
                                                      for s in cpu.values()}
    by_op_gpu: dict[tuple[str, float], nmc.Series] = {(s.op, s.selectivities[0] if s.selectivities else 0.05): s
                                                      for s in zc.values()}
    by_op_staged: dict[tuple[str, float], nmc.Series] = {
        (s.op, s.selectivities[0] if s.selectivities else 0.05): s for s in staged.values()}

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 2.65), layout="constrained")
    points: list[dict] = []
    for (op, sel), series_cpu in sorted(by_op_cpu.items()):
        series_gpu = by_op_gpu.get((op, sel))
        if series_gpu is None:
            continue
        cpu_fit = series_cpu.fit()
        gpu_fit = series_gpu.fit()
        if cpu_fit is None or gpu_fit is None:
            continue
        cross = nmc.breakeven_x(gpu_fit, cpu_fit, lower=1.0, upper=1e12)
        if cross is None:
            continue
        points.append({"op": op, "selectivity": sel, "tokens": cross / series_cpu.sizes[0]
                       * series_cpu.tokens[0] if series_cpu.tokens and series_cpu.sizes else 0.0,
                       "bytes": cross, "mode": "zero-copy"})
        staged_series = by_op_staged.get((op, sel))
        if staged_series is not None:
            staged_fit = staged_series.fit()
            cross_staged = (nmc.breakeven_x(staged_fit, cpu_fit, lower=1.0, upper=1e12)
                            if staged_fit is not None else None)
            if cross_staged is not None:
                points.append({"op": op, "selectivity": sel, "bytes": cross_staged,
                               "tokens": cross_staged / series_cpu.sizes[0] * series_cpu.tokens[0],
                               "mode": "staged"})
    if not points:
        plt.close(fig)
        return _skipped(key, title,
                        "no op has >= 2 measured sizes on both CPU and iGPU (break-even undefined)")

    frame = pd.DataFrame(points)
    for mode, marker, linestyle in (("zero-copy", "o", "-"), ("staged", "s", "--")):
        subset = frame[frame["mode"] == mode]
        for op, group in subset.groupby("op"):
            group = group.sort_values("selectivity")
            ax.plot(group["selectivity"], group["bytes"] / 2**20, marker=marker,
                    linestyle=linestyle, color=OP_COLOURS[op],
                    label=f"{SHORT[op]} ({'zc' if mode == 'zero-copy' else 'st'})")
    ax.set_xscale("log")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("selectivity $\\rho$ (fraction of blocks)")
    ax.set_ylabel("break-even pool size (MiB)")
    ax.set_title("above the line the iGPU wins, below it the CPU")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.26),
              handlelength=1.0, columnspacing=0.5)
    pdf_path, png_path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=pdf_path, status="ok",
                        reason=f"png preview: {png_path.name}",
                        experiment_ids=sorted({eid for s in list(cpu.values()) + list(zc.values())
                                               for eid in s.experiment_ids}))


# ---------------------------------------------------------------------------
# Figure 3: UMA contention shift
# ---------------------------------------------------------------------------
def _bootstrap_ci(values: Sequence[float], *, resamples: int = 2000, alpha: float = 0.05,
                  seed: int = 12345) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean. Deterministic (fixed seed)."""
    data = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if data.size == 0:
        return (float("nan"), float("nan"))
    if data.size == 1:
        return (float(data[0]), float(data[0]))
    rng = np.random.default_rng(seed)
    means = rng.choice(data, size=(resamples, data.size), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def fig3_uma_contention(inputs: PaperInputs, out_dir: Path, dpi: int = 300) -> FigureResult:
    key = "fig3_uma_contention_shift"
    title = ("Fig. 3. UMA contention: clock-expected (APU power) vs unexplained "
             "(fabric/memory) slowdown")
    _style()
    table = nmc.contention_table(inputs.root)
    if table.empty:
        return _skipped(key, title, "no contention.json with a KV primary stream in the dataset")

    table = table.copy()
    table["log_observed"] = np.log(table["primary slowdown"].clip(lower=1e-9))
    table["log_clock"] = np.log(table["clock_expected_slowdown"].replace(0, np.nan))
    table["log_unexplained"] = np.log(table["unexplained_slowdown"].replace(0, np.nan))
    groups = []
    for (op, backend), group in table.groupby(["op", "kv backend"]):
        observed = group["log_observed"].tolist()
        clock = group["log_clock"].fillna(0.0).tolist()
        unexplained = group["log_unexplained"].fillna(0.0).tolist()
        groups.append({
            "label": f"{SHORT.get(op, op)}\n({backend})",
            "clock": clock,
            "unexplained": unexplained,
            "observed": observed,
        })

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 2.55), layout="constrained")
    xs = np.arange(len(groups))
    clock_means = [float(np.mean(g["clock"])) if g["clock"] else 0.0 for g in groups]
    unexplained_means = [float(np.mean(g["unexplained"])) if g["unexplained"] else 0.0 for g in groups]
    ax.bar(xs, clock_means, width=0.62, color=OKABE_ITO["sky"], label="clock-expected (APU power)")
    ax.bar(xs, unexplained_means, width=0.62, bottom=clock_means,
           color=OKABE_ITO["vermillion"], label="unexplained (fabric/memory)")
    for index, group in enumerate(groups):
        lo, hi = _bootstrap_ci(group["unexplained"])
        total = clock_means[index] + unexplained_means[index]
        ax.plot([index, index], [total - (hi - unexplained_means[index]) if math.isfinite(hi) else total,
                                 total + (unexplained_means[index] - lo) if math.isfinite(lo) else total],
                color="k", linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([g["label"] for g in groups], rotation=45, ha="right")
    ax.set_ylabel("log slowdown (0 = none)")
    ax.axhline(0.0, color="k", linewidth=0.6, linestyle=":")
    top = max(clock_means[index] + unexplained_means[index] for index in range(len(groups)))
    ax.set_ylim(min(0.0, min(clock_means) * 1.2), top * 1.95 + 0.05)
    ax.set_title("observed log slowdown =\nclock-expected + unexplained", pad=2)
    ax.legend(loc="upper left", handlelength=1.1, fontsize=MIN_FONT_PT)
    ax.grid(True, axis="y", alpha=0.3)
    pdf_path, png_path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=pdf_path, status="ok",
                        reason=f"png preview: {png_path.name}; bars are a log decomposition",
                        experiment_ids=[])


# ---------------------------------------------------------------------------
# Figure 4: Modeled NMC placement regions
# ---------------------------------------------------------------------------
def fig4_nmc_regions(inputs: PaperInputs, out_dir: Path, dpi: int = 300) -> FigureResult:
    key = "fig4_nmc_breakeven_regions"
    title = (f"Fig. 4. {nmc.LABEL} placement map over (m_bw, T_launch) and working set")
    _style()
    if inputs.calibration.b_host_peak_gbps <= 0.0:
        return _skipped(key, title, inputs.calibration.b_host_peak_source)

    tokens = [256, 1024, 4096, 16384, 32768, 65536]
    template = nmc.Geometry()
    # Host comparison: the measured best-host line (min(CPU, iGPU zero-copy)) fitted in
    # pool bytes. Outside the measured size range the fit is an extrapolation and the
    # figure says so - it is never presented as a measurement.
    host_lines: dict[str, tuple[nmc.Line, int, int]] = {}
    cpu = {s.op: s for s in inputs.cpu_series().values()}
    gpu = {s.op: s for s in inputs.gpu_series("zero-copy").values()}
    measured_min, measured_max = float("inf"), 0.0
    for op in OPS:
        sizes: list[float] = []
        times: list[float] = []
        series_cpu = cpu.get(op)
        if series_cpu is not None:
            for size, time_ms in zip(series_cpu.sizes, series_cpu.times):
                other = nmc.interpolate(gpu[op], size) if op in gpu else float("nan")
                sizes.append(size)
                times.append(min(time_ms, other) if math.isfinite(other) and other > 0 else time_ms)
        series_gpu = gpu.get(op)
        if not sizes and series_gpu is not None:
            sizes = list(series_gpu.sizes)
            times = list(series_gpu.times)
        fit = nmc.fit_line(sizes, times) if len(sizes) >= 2 else None
        if fit is not None:
            host_lines[op] = (fit, int(min(sizes)), int(max(sizes)))
            measured_min = min(measured_min, min(sizes))
            measured_max = max(measured_max, max(sizes))
    if not host_lines:
        return _skipped(key, title, "no KV operation has >= 2 measured working sets to fit")

    alphas = {op: (1.0 if op in nmc.COALESCED else min(nmc.ALPHA_GRID)) for op in OPS}
    m_bw_values = sorted(nmc.M_BW_GRID)
    launch_values = sorted(nmc.T_LAUNCH_US_GRID)
    fig, axes = plt.subplots(len(m_bw_values), len(launch_values),
                             figsize=(DOUBLE_COLUMN_IN, 3.0), squeeze=False, sharey=True,
                             layout="constrained")
    image = None
    for row, m_bw in enumerate(m_bw_values):
        for col, launch in enumerate(launch_values):
            ax = axes[row][col]
            grid = np.full((len(OPS), len(tokens)), np.nan)
            for i, op in enumerate(OPS):
                if op not in host_lines:
                    continue
                fit, lo, hi = host_lines[op]
                params = nmc.ModelParams(m_bw=m_bw, t_launch_us=launch, alpha=alphas[op],
                                         b_host_peak_gbps=inputs.calibration.b_host_peak_gbps,
                                         f_nmc_gflops=None)
                for j, count in enumerate(tokens):
                    geometry = nmc.Geometry(tokens=count, layers=template.layers,
                                            kv_heads=template.kv_heads, head_dim=template.head_dim,
                                            block_tokens=template.block_tokens,
                                            element_bytes=template.element_bytes)
                    if not (lo <= geometry.pool_bytes <= hi):
                        continue  # outside the measured range: not claimed
                    _, total, flops = nmc.traffic(op, geometry, 0.05)
                    model_ms = nmc.t_nmc_ms(total, flops, params)
                    host_ms = fit.at(geometry.pool_bytes)
                    if model_ms > 0 and host_ms > 0:
                        grid[i, j] = host_ms / model_ms
            image = ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=2.0,
                              origin="lower")
            ax.set_xticks(range(len(tokens)))
            ax.set_xticklabels([f"{t // 1024}k" if t >= 1024 else str(t) for t in tokens],
                               rotation=90, fontsize=MIN_FONT_PT)
            ax.set_yticks(range(len(OPS)))
            ax.set_yticklabels([SHORT[op] for op in OPS],
                               fontsize=MIN_FONT_PT if col == 0 else 0)
            ax.axhline(len(nmc.COALESCED) - 0.5, color="k", linewidth=0.6)
            # Column headers only on the top row and row labels only on the left column: a
            # title on every panel collides with the tick labels of the panel above it.
            if row == 0:
                ax.set_title(f"T_launch = {launch:g} $\\mu$s", fontsize=MIN_FONT_PT)
            if col == 0:
                ax.set_ylabel(f"m_bw = {m_bw:g}x", fontsize=MIN_FONT_PT)
            if row == len(m_bw_values) - 1:
                ax.set_xlabel("tokens per layer", fontsize=MIN_FONT_PT)
            ax.tick_params(length=1.5, pad=1)
    fig.suptitle(f"{nmc.LABEL} speedup vs the best measured host (>1 = device wins; "
                 "blank = outside the measured size range)", fontsize=MIN_FONT_PT, y=0.98)
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.85, pad=0.01,
                     label=f"{nmc.LABEL} speedup vs best host")
    pdf_path, png_path = _save(fig, out_dir, key, dpi)
    return FigureResult(key=key, title=title, path=pdf_path, status="ok",
                        reason=f"png preview: {png_path.name}; {nmc.LABEL}, not measured",
                        experiment_ids=[])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
BUILDERS = (
    ("fig1_op_taxonomy_efficiency", fig1_op_taxonomy),
    ("fig2_cpu_vs_gpu_breakeven", fig2_cpu_vs_gpu_breakeven),
    ("fig3_uma_contention_shift", fig3_uma_contention),
    ("fig4_nmc_breakeven_regions", fig4_nmc_regions),
)


def build_all(root: str | Path, out_dir: str | Path, dpi: int = 300,
              include_synthetic: bool = False) -> list[FigureResult]:
    """Builds all four figures; a failing figure becomes a skipped result, never a crash."""
    inputs = load_inputs(root, include_synthetic=include_synthetic)
    out = Path(out_dir)
    results: list[FigureResult] = []
    for key, builder in BUILDERS:
        try:
            results.append(builder(inputs, out, dpi))
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed silently
            results.append(_skipped(key, key, f"figure failed: {exc}"))
    return results


def figure_index(results: Iterable[FigureResult]) -> pd.DataFrame:
    return pd.DataFrame([
        {"figure": result.key, "title": result.title, "status": result.status,
         "path": str(result.path) if result.path else "", "reason": result.reason,
         "experiments": ",".join(result.experiment_ids)}
        for result in results
    ])
