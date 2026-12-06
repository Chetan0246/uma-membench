# UMA-MemBench

A reproducible memory-characterization suite for **CPU and integrated-GPU unified-memory
workloads**, aimed at research into KV-cache processing, memory contention, data movement and
near-memory computing.

The design constraint that shapes everything: **a benchmark that cannot prove what it measured is
worthless.** Every run records its hardware, its build flags, its exact configuration, the warm-up
count, every repetition, the derived statistics — and refuses to report anything if its own
correctness check fails.

**Status: M4 and M5 complete.** CPU/GPU timing split, zero-copy and staged GPU memory
paths, five verified Vulkan KV kernels, and a measured GPU roofline; see docs/roadmap.md for the
gate outcome and its honest caveats. Eight CPU workloads, working-set sweeps, per-run verification, and
concurrent CPU + integrated-GPU conditions with baselines, randomised ordering, cooldown, measured
clocks/thermals and derived slowdown/interference ratios, and a KV-shaped workload module (scan,
scoring, top-k, gather, compaction, quantize/dequantize, metadata traversal) over configurable
synthetic KV caches. The GPU backend implements read kernels (`strided-read`, `sequential-read`,
`random-read`).

---

## Quick start

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C build
ctest --test-dir build --output-on-failure      # ~2 s

# One experiment, exactly as documented
./build/uma-bench cpu --workload sequential-read --size-mb 256 --threads 1 --repetitions 10

# Working-set sweep (one experiment per size)
./build/uma-bench cpu --workload sequential-read --sweep 32KiB,1MiB,16MiB,256MiB --threads 1

# Sizes derived from the discovered cache hierarchy (nothing hard-coded)
./build/uma-bench cpu --workload pointer-chase --sweep-preset caches --threads 1

# Dry run: resolve and print the configuration without measuring
./build/uma-bench cpu --workload random-read --size 64MiB --threads 8 --dry-run

# Concurrency: baselines + both streams at once
./build/uma-bench contention --cpu-workload sequential-read --cpu-size 64MiB --threads 4 \
    --gpu-workload strided-read --gpu-size 64MiB --gpu-stride 8B \
    --warmup 3 --repetitions 10 --sets 2 --cooldown-ms 800 --order-seed 11 \
    --scenario seq-cpu__seq-gpu --out results/contention

# the full matrix used for the reference table (8 scenarios, ~70 s)
./scripts/contention_matrix.sh ./build/uma-bench samples/contention

# KV-shaped workloads (synthetic; geometry from a checked-in profile)
./build/uma-bench kv --profile experiments/kv_profiles/llama3_8b_4k.json --op gather --threads 8
./build/uma-bench kv --op scan --tokens 4096 --layers 32 --kv-heads 8 --head-dim 128 \
    --dtype fp16 --block-tokens 16 --threads 8 --pin physical --out results/kv

# GPU KV kernels (oracle-verified) and the memory-path / roofline calibration
./build/uma-bench kv --backend vulkan --gpu-memory zero-copy \
    --profile experiments/kv_profiles/llama3_8b_4k.json --op scan --out results/gpu-scan
./scripts/gpu_baseline.sh ./build/uma-bench results/gpu_baseline

# KV size x selectivity sweep (pinned, FP16 decode path recorded per run)
./build/uma-bench kv --profile experiments/kv_profiles/llama3_8b_4k.json --op gather \
    --pin physical --threads 8 --sweep-tokens 256,1024,4096 \
    --sweep-selectivity 0.01,0.05,0.25 --out results/kv-sweep
./scripts/kv_cpu_sweep.sh ./build/uma-bench samples/kv-sweep
./scripts/kv_matrix.sh ./build/uma-bench samples/kv

# Full research report (pandas + matplotlib): tables, figures, Markdown, JSON
python3 analysis/analyze.py --input samples/ --output reports/

# Lightweight per-dataset checks (stdlib only)
PYTHONPATH=python python3 -m uma_membench kv-summary samples/kv
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind ops --out samples/kv/ops.png
PYTHONPATH=python python3 -m uma_membench verify samples/cpu-sweep
PYTHONPATH=python python3 -m uma_membench contention-summary samples/contention/threads4-seq-cpu__seq-gpu
PYTHONPATH=python python3 -m uma_membench contention-summary samples/contention/latency-cpu__seq-gpu --robust
PYTHONPATH=python python3 -m uma_membench contention-matrix  samples/contention --out-png matrix.png
PYTHONPATH=python python3 -m uma_membench summary samples/cpu-sweep
PYTHONPATH=python python3 -m uma_membench plot samples/cpu-sweep \
    --metric latency_ns_per_access --out results/plots/latency.png
```

The CLI is `uma-bench <cpu|gpu|run> [flags]`. `run` is the M0-compatible flat form
(`--set key=value`), so old configurations keep working. A config file can replace the flags:

```sh
./build/uma-bench cpu --config experiments/cpu_latency_chase.conf
```

## Workloads

| Workload | What it does | Counted bytes per pass | Reported |
|---|---|---|---|
| `sequential-read` | contiguous 64-bit loads | `elements × 8` | GB/s |
| `sequential-write` | contiguous 64-bit stores | `elements × 8` | GB/s |
| `sequential-rmw` | load + add + store | `elements × 16` | GB/s |
| `strided-read` | loads spaced by `--stride` (default 64 B) | `elements × 8` | GB/s |
| `strided-write` | stores spaced by `--stride` | `elements × 8` | GB/s |
| `random-read` | every slot once, seeded permutation | `elements × 8` | GB/s |
| `random-write` | every slot once, seeded permutation | `elements × 8` | GB/s |
| `pointer-chase` | dependent-load chain (Hamiltonian cycle) | not counted | ns/access |
| `stream-copy` | src read + dst write (extra baseline) | `elements × 16` | GB/s |

`elements = working_set / stride`. `sequential-*` is defined as element stride (8 B); passing a
larger `--stride` to it is refused with a pointer to `strided-read`. `random-*` visits every slot
exactly once — counted bytes are exact, not estimated. Latency is ns; everything else is
**effective** bandwidth over *useful* bytes (never DRAM bandwidth — see below).

## What a run produces

```
<out>/<experiment_id>/
├── metadata.json   full record; written last, so its presence = a completed run
├── raw.csv         every repetition, every thread, every metric (phase prepare/warmup/measured/finalize)
└── summary.csv     n, mean, median, stdev, min, max, p05/p95/p99, cv, outliers
<out>/sweep-summary.csv   (sweeps only) one row per experiment
```

Setup cost (`alloc_ms`, `init_ms`) and verification cost (`verify_ms`, `verify_ok`) are recorded in
their own phases and excluded from the statistics.

## Measured on the reference machine

Ryzen 7 250 (8C/16T), DDR5 UMA, Fedora 44 / kernel 7.3.3, GCC 16.2.1, `-O3 -march=x86-64-v3`,
governor `powersave`, EPP `balance_performance`. 3 warm-up + 10 measured repetitions, 1 thread.
Saved, reproducible copies: [`samples/cpu-sweep/`](samples/REPRODUCE.md).

Working-set sweep (medians; cv in parentheses):

| Working set | `sequential-read` | `pointer-chase` |
|---|---|---|
| 32 KiB | 95.1 GB/s (cv 0.20) | 1.27 ns (0.25) |
| 1 MiB | 75.2 GB/s (0.03) | 10.45 ns (0.03) |
| 16 MiB | 53.7 GB/s (0.17) | 48.96 ns (0.15) |
| 256 MiB | 24.3 GB/s (0.04) | 104.29 ns (0.009) |

All eight workloads at 64 MiB, 1 thread:

| Workload | median | stdev |
|---|---|---|
| `sequential-read` | 24.21 GB/s | 0.59 |
| `sequential-write` | 17.24 GB/s | 1.33 |
| `sequential-rmw` | 30.18 GB/s | 1.31 |
| `strided-read` (64 B) | 3.02 GB/s | 0.09 |
| `strided-write` (64 B) | 2.18 GB/s | 0.10 |
| `random-read` | 1.29 GB/s | 0.03 |
| `random-write` | 1.10 GB/s | 0.06 |
| `pointer-chase` | 96.0 ns/access | 4.02 |

These are observations of one machine in one session, not product claims. They are also not
"achieved" numbers: the DRAM points are single-core, unpinned and DVFS-governed. The strided rows
count 8 of every 64 bytes, which is why 3.02 GB/s useful takes the same wall time as 24 GB/s
sequential.

## Concurrent CPU + GPU conditions

Each contention scenario runs three conditions — `cpu_only`, `gpu_only` (only if the GPU probe
verifies a zero-copy device) and `concurrent` — in a **randomised order** from a recorded seed,
repeated `--sets` times, with a configurable cooldown. Baselines and the concurrent run execute the
*same* backend code with the same `Config`; the only difference is that the concurrent run releases
both streams through two shared rendezvous points (before warm-up, and before the measured window).

What is recorded beyond a normal run: per-row backend, both streams' workload parameters, thread
count, synchronisation mechanism and measured `warmup_wait_us` / `measured_skew_us`, before/at-start
/after thermal samples, **clock samples taken across the measured window** (~2 ms interval),
RAPL package energy, the realised condition order, and the cooldown.

Derived per set (`contention-ratios.csv`, `contention.json`, and re-derived with bootstrap CIs in
Python): CPU and GPU slowdown, combined effective rate, interference ratio, and a **clock
accounting** decomposition (`clock_expected_slowdown`, `unexplained_slowdown`) so a rate change is
not silently attributed to memory.

Association, not causation: uncore PMU counters are unavailable here, so no number is called DRAM
controller bandwidth and no resource is named as a cause. See
[docs/contention_methodology.md](docs/contention_methodology.md).

Saved reference matrix: [`samples/contention/`](samples/contention/) — 8 scenarios, 2 sets each,
medians with 95 % bootstrap CIs. Headline: a CPU throughput stream lost ~half its effective rate
under GPU load (slowdown ≈ 2.0, CI 1.97–2.26 at 4 threads) while a pointer-chase **latency** stream
was essentially unaffected (1.008), and the measured CPU clock ratio (0.56–0.62 in that scenario)
explains part of the throughput loss but not all of it.

## KV-shaped workloads

`uma-bench kv` runs seven operations over a synthetic KV pool whose layout, traffic accounting and
validation rules are defined in [docs/kv_workload_model.md](docs/kv_workload_model.md):

| Operation | Useful bytes | Total traffic |
|---|---|---|
| `scan` | `pool_bytes` | = useful |
| `scoring` | `pool_bytes + blocks*4` | = useful |
| `topk` | `blocks*4 + k*4` | = useful |
| `gather` | `2 * k * block_bytes` | = useful |
| `compact` | `2*k*block_bytes + 2*k*16` | = useful |
| `quant` | `n*elem_bytes + n*4` | useful `+ 2n` (int8 intermediate) |
| `metadata` | `blocks*16` | = useful |

Every run compares its outputs against a single-threaded reference (XOR folds, bitwise scores, index
arrays, `memcmp`, the exact int8 intermediate) and reports allocation/init/reference/verify time in
separate phases. FP16 is a *storage* format (binary16 storage, FP32 arithmetic); `bf16`/`fp8`/int8
*storage* are rejected with a message naming what is supported. Decoding uses `_mm256_cvtph_ps`
(8 lanes) with a fused-multiply-add accumulation in `f16c` mode, and a scalar decoder in `scalar`
mode; both decode bitwise-identically and `--fp16-conv` records which path a run used. Nothing here claims to reproduce a
real model's KV behaviour — see the doc's scope statement.

Saved sample: [`samples/kv/`](samples/kv/) — 15 runs, all matching their reference. Headline:
scan ≈ 23 GB/s and gather ≈ 31 GB/s useful at a 256 MiB pool; top-k is a 2.2 ms latency operation
touching 0.03 MiB; `block_scoring` on fp16 storage was conversion-bound before M4 (5.6 GB/s); the vectorised
decode now reaches 23.6 GB/s (scalar mode still measures 5.6 GB/s, which is the honest cost of the
reference decoder).

## KV operations under UMA contention (M6)

```sh
# a CPU KV operation against a sustained GPU aggressor
./build/uma-bench contention --kv-op gather --kv-backend cpu --pin physical \
    --kv-profile experiments/kv_profiles/llama3_8b_4k.json --kv-tokens 1024 --kv-selectivity 0.05 \
    --gpu-workload random-read --gpu-size 64MiB --sets 3 --cooldown-ms 1000 \
    --vulkan-device 0 --out results/kv-contention

# a GPU KV operation against a pinned 4-thread CPU aggressor
./build/uma-bench contention --kv-op scan --kv-backend gpu --gpu-memory zero-copy \
    --kv-profile experiments/kv_profiles/llama3_8b_4k.json --kv-tokens 1024 \
    --cpu-workload sequential-read --cpu-size 256MiB --threads 4 --pin physical \
    --sets 3 --vulkan-device 0 --out results/kv-contention-gpu
```

The condition set is `primary_only` / `aggressor_only` / `concurrent`, randomised per set with a
recorded seed, repeated (`--sets >= 3`), with two shared start gates (`warmup_wait_us`,
`measured_skew_us`), ~2 ms clock sampling, RAPL energy and the clock decomposition
(`clock_expected_slowdown`, `unexplained_slowdown`). Every KV pass is reference-verified; a
mismatch exits **5** before any `metadata.json` is written. `contention-ratios.csv` gained a
primary/secondary view (`primary_stream`, `primary_slowdown`, ...) alongside the backend-keyed
`cpu_*`/`gpu_*` columns, so a GPU KV stream is never read as "the CPU baseline". Reproduce the
representative matrix with `scripts/kv_contention_matrix.sh` (cache-fit and DRAM-bound points at
5 % and 25 % selectivity; aborts if the Vulkan device is not the AMD iGPU).

## Modeled NMC break-even and IEEE CAL figures (M7)

The analytical layer lives in `analysis/umb_analysis/` and is *labelled as a model everywhere*:

```sh
python3 analysis/paper.py --input results/paper_dataset --output reports/paper
# or, from a stored dataset with no hardware access at all:
./scripts/reproduce_paper.sh results/paper_dataset reports/paper
```

| Artefact | What it contains |
|---|---|
| `modeled_nmc_times.csv` | `T_nmc_ms(o) = T_launch_ms + max(total_bytes/(alpha_o·m_bw·B_host_peak), flops/F_nmc)·1e3` over `m_bw` ∈ {2,4,8}, `T_launch` ∈ {1,5,20} µs, `alpha_o` = 1.0 (coalesced) or {0.25,0.5,0.75} + the measured random/sequential anchor (irregular), `F_nmc` ∈ {0.1,0.25}·`F_gpu_peak` |
| `modeled_nmc_breakeven.csv` | exact `S*` (MiB, tokens) and `rho*` against the measured CPU, iGPU zero-copy, iGPU staged, GPU roofline and best-host series |
| `modeled_nmc_contention.csv` | the M6 slowdown / clock decomposition per scenario and set |
| `fig1..fig4.pdf` | 7.16 in / 3.5 in wide vector figures: op taxonomy, CPU-vs-iGPU phase diagram, contention decomposition, Modeled NMC placement map |
| `paper_audit.json`, `paper_summary.json` | dataset verdict (verification, devices, durations, `eta_gpu <= 1.05`, CV, clock drift, deterministic regeneration) and the headline numbers |

Boundary collapse is a unit test: with `m_bw = 1`, `alpha = 1`, `T_launch = T_dispatch_min`,
`B_host_peak = B_gpu_peak` and `F_nmc = F_gpu_peak` the model equals the M5 roofline within
1e-9 — anything else is a modelling bug, not a result. `F_gpu_peak` is *not* calibrated on this
machine, so the compute term is reported unavailable rather than estimated, and every
model-derived column, table and figure title carries the `Modeled NMC` label.

## Analysis pipeline

`analysis/analyze.py` reads every experiment directory under `--input` and emits a report, CSVs,
figures and a JSON summary:

```sh
python3 analysis/analyze.py --input samples/ --output reports/
```

It produces working-set/stride/thread sweeps, a sequential-vs-random comparison, CPU-only vs
GPU-only vs concurrent throughput, an interference view, a KV operation comparison, run-to-run
variability box plots, a coverage matrix of which analyses the data supports, five CSV tables, a
Markdown report (setup, hardware/software configuration, workload definitions, methodology,
results, limitations, reproduction commands) and `summary.json`.

Rules it enforces, because a report is the easiest place to accidentally mislead:

* statistics are recomputed from `raw.csv` measured rows only — setup and verification rows are
  excluded, and every raw repetition is preserved in `variability.csv`;
* outliers are **counted** (IQR) and never removed;
* each experiment carries a provenance key hashed from CPU model, kernel, `-march`, compiler,
  build type, governor/EPP and GPU driver — tables label it and figures are built per group, so two
  machines or two build flags are never silently averaged;
* every analysis is either produced or reported as *insufficient data* with the concrete reason
  (and `10_analysis_coverage.png` shows the matrix);
* a plot series varies exactly one configuration field, so a stride sweep cannot masquerade as a
  working-set curve;
* synthetic datasets are excluded unless `--include-synthetic` is passed, and then every table row
  is labelled and the report opens with a warning banner.

See [analysis/README.md](analysis/README.md). Verified with pandas 3.0.3, numpy 2.4.6,
matplotlib 3.10.9.

## Effective bandwidth is not DRAM bandwidth

`effective_bandwidth_gbps` = counted bytes / elapsed. At `stride > 8 B` the CPU still fetches whole
cache lines, so real traffic exceeds the counted bytes (by ~8× at 64 B stride). Measuring actual
DRAM traffic needs the `amd_umc`/`amd_df` PMU counters, which are blocked on this platform
(`perf_event_paranoid=2`) without privileges. This tool therefore reports `elapsed_ms` alongside
every rate and never labels an inference as a measurement. Full definitions:
[docs/experiment_methodology.md §2–3](docs/experiment_methodology.md).

## Verification before performance

Every run checks itself before any number is reported:

| Workloads | Check | Cost |
|---|---|---|
| reads | sum of accumulator values == reference sum × passes | every repetition |
| writes | full scan: every element holds the last written value | once, `finalize` |
| `sequential-rmw` | full scan against a closed-form expected value | once, `finalize` |
| `stream-copy` | full scan: destination equals source | once, `finalize` |
| `pointer-chase` | each chain is a single Hamiltonian cycle | once, `finalize` |

A failure exits **5** and leaves the experiment directory without `metadata.json`, so a broken
measurement cannot be mistaken for data. `ctest` additionally asserts all of this on every workload.

## Build options

| Option | Default | Notes |
|---|---|---|
| `UF16C` / `--fp16-conv` | `auto` | KV FP16 decode path (`auto|f16c|scalar`); resolved value is recorded per run |
| `UMB_MARCH` | `x86-64-v3` | explicit `-march`; `native` is **rejected** because it is not reproducible across machines. (GCC resolves this Zen 4 Hawk Point part to `znver4`, which is correct — see `docs/environment_report.md` §6.) |
| `UMB_ENABLE_VULKAN` | `ON` | `OFF` builds a guaranteed CPU-only binary; the GPU backend then reports why |
| `UMB_BUILD_TESTS` | `ON` | builds `umb_tests` |

The engine is compiled `-O3` regardless of `CMAKE_BUILD_TYPE` (recorded in
`software.cxx_flags`): at `-O2` GCC declines to vectorise the streaming loops and the benchmark
would measure codegen instead of memory.

## Command line (summary)

```
uma-bench cpu --workload <name> [--size SIZE | --size-mb N] [--threads N] [--stride SIZE]
              [--warmup N] [--repetitions N] [--seed N] [--accumulators 1|4]
              [--max-size SIZE] [--out DIR] [--sweep LIST | --sweep-preset caches]
              [--name TEXT] [--experiment-id ID] [--force] [--dry-run]
uma-bench gpu --workload strided-read [...]      Vulkan; strided-read only
uma-bench contention [--cpu-workload W --gpu-workload W ...]
uma-bench contention --kv-op OP [--kv-backend cpu|gpu] [--kv-profile FILE] [--kv-tokens N]
                     [--kv-selectivity R] [--fp16-conv auto|f16c|scalar]
                     [--gpu-memory zero-copy|staged] [--vulkan-device IDX]
                     [--gpu-workload W --gpu-size SIZE]       (KV on the CPU)
                     [--cpu-workload W --cpu-size SIZE --threads 4|8]  (KV on the GPU)
                     [--pin none|physical|compact] [--sets N --cooldown-ms N --order-seed N]
uma-bench kv --op OP [--profile FILE] [--sweep-tokens LIST] [--sweep-selectivity LIST] [...]
uma-bench run [--set key=value]                  legacy flat form
uma-bench --list-backends | --print-hardware | --version | --help
```

Paper pipeline:

```
scripts/run_paper_dataset.sh <out_dir> [--smoke]   measure the M4/M5/M6 dataset
scripts/reproduce_paper.sh <dataset> <paper_dir>   tables, summary, audit, 4 PDFs (no hardware)
scripts/gpu_baseline.sh <uma-bench> <out_dir>      B_gpu_peak (best of 64/256 MiB), T_dispatch_min
scripts/kv_contention_matrix.sh <uma-bench> <out>  representative KV contention grid
```

Exit codes: `0` ok, `1` usage, `2` config, `3` backend unavailable, `4` runtime, `5` verification.

## Repository layout

```
uma-membench/
├── CMakeLists.txt, cmake/version.h.in
├── include/umembench/     cli, config, types, error, hardware, backend, workload, timing,
│                          stats, serialize, runner
├── src/                   one TU per module; backends/{cpu,vulkan,factory}.cpp
├── shaders/memtouch.comp  Vulkan kernel (glslc -mfmt=c at build time)
├── tests/                 128 C++ cases: unit, per-workload smoke, CLI, sweep, schema, contention
├── python/uma_membench/   io.py, stats.py, plots.py, cli.py  (stdlib except matplotlib)
├── experiments/*.conf     checked-in configurations
├── analysis/              research report pipeline (pandas + matplotlib) + tests
├── analysis/umb_analysis/ loader, summary, figures, report, roofline, nmc_model, paper_figures
├── samples/cpu-sweep/     saved sample experiments + reproduction instructions
├── scripts/               sweep/contention/kv/gpu-baseline + run_paper_dataset + reproduce_paper
├── docs/, results/ (generated)
```

## Research validity

The instrument was audited against 16 failure modes (byte accounting, latency, compiler
elimination, GPU synchronisation, timing phases, cache assumptions, thread bugs, data races, random
patterns, KV accounting, CPU/GPU comparability, metadata, statistics, units, reproducibility,
allocation safety). **1 critical and 3 high-severity findings were found and fixed**, each with a
regression test:

* host-mapped Vulkan memory was used without flush/invalidate on non-coherent memory types;
* a worker exception could deadlock every barrier and hang the experiment;
* GPU runs recorded the CPU byte-counting rule in their metadata;
* concurrent writes to a `volatile` optimisation sink were a data race.

See [docs/research_validity_audit.md](docs/research_validity_audit.md). The tool is now internally
consistent, but it is *not* research-grade for claims that need hardware counters, cross-machine
comparison, or real-model KV behaviour — see [docs/known_limitations.md](docs/known_limitations.md).

## Limitations (explicit)

* **GPU read kernels only.** `strided-read`, `sequential-read` and `random-read`; write/copy/rmw
  and latency kernels do not exist for the GPU, and other workloads are refused rather than
  mislabelled.
* **No PMU counters** → no DRAM traffic, no stall attribution, no cycle counts (see above).
* **No affinity/frequency pinning** → variance is real and reported (`cv`, min/max, per-thread
  rows); the 32 KiB latency point still shows cv ≈ 0.26.
* **Single NUMA node, single package** — no NUMA policy support.
* **Concurrency exists, attribution does not** — CPU+GPU conditions are implemented and measured,
  but without PMU counters a slowdown cannot be assigned to DRAM, L3 or driver CPU time.
* **DIMM speed not recorded** (DMI is root-only here); recorded as absent, never guessed.
* **No licence file yet** — the "open-source" goal is not legally satisfied until the owner picks
  one (roadmap).

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | modules, interfaces, lifecycle, error handling, reproducibility and testing strategy |
| [docs/experiment_methodology.md](docs/experiment_methodology.md) | per-workload byte definitions, precision rules, kernel shape, verification, noise sources, reference observations |
| [docs/result_schema.md](docs/result_schema.md) | exact JSON/CSV schema (1.1), invariants, 1.0→1.1 mapping |
| [docs/contention_methodology.md](docs/contention_methodology.md) | concurrency design, synchronisation, clock/thermal measurement, ratios, correlation vs causation, outliers |
| [docs/kv_workload_model.md](docs/kv_workload_model.md) | KV layout, per-operation traffic, dtype support, validation and top-k rules, profiles, non-claims |
| [analysis/README.md](analysis/README.md) | what the report pipeline produces and the rules it enforces |
| [docs/research_validity_audit.md](docs/research_validity_audit.md) | independent audit: 16 failure modes, severities, what was fixed and what remains |
| [docs/known_limitations.md](docs/known_limitations.md) | consolidated limits (no PMU counters, unpinned clocks, synthetic KV, partial GPU coverage, …) |
| [docs/reproduction_guide.md](docs/reproduction_guide.md) | build → verify → regenerate artefacts → check a number came from its run |
| [docs/roadmap.md](docs/roadmap.md) | milestones and what is deliberately missing |
| [docs/environment_report.md](docs/environment_report.md) | the discovery this platform's decisions rest on |
| [samples/REPRODUCE.md](samples/REPRODUCE.md) | how to regenerate the saved sample experiment |
