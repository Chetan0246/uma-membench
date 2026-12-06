# Contention methodology

**Research question.** How does concurrent CPU and integrated-GPU memory activity affect
effective throughput, latency and interference on a unified-memory system?

This document defines what the tool actually does, what it measures, what it cannot measure, and
how a result must be read. It exists because the honest answer to the question is narrower than
the question suggests: without hardware counters, co-execution effects can be *observed and
quantified*, but not *attributed to a resource*.

---

## 1. Conditions

Every contention experiment is a set of three conditions over the same two workload definitions:

| Condition | CPU stream | GPU stream | Gate |
|---|---|---|---|
| `cpu_only` | runs | not running | none |
| `gpu_only` | not running | runs | none |
| `concurrent` | runs | runs | two shared rendezvous points (§3) |

* **The workload definitions are identical across conditions by construction, not by convention.**
  Baselines and the concurrent condition call the same backend `run()` implementations with the
  same `Config`; the only difference is whether the gate callbacks are set. There is no second
  "baseline code path" that could drift.
* If the GPU probe does not verify a device *and* a `DEVICE_LOCAL|HOST_VISIBLE` memory type, the
  GPU conditions are **not run**. The report records `device_found=false` and the reason, and no
  GPU number is invented or extrapolated.
* Each condition is written as a normal experiment directory (`metadata.json`, `raw.csv`,
  `summary.csv`), so any single result can be re-analysed independently of the set.
* **Since M6 one of the two streams can be a KV operation.** With `--kv-op` the condition set
  becomes `primary_only` / `aggressor_only` / `concurrent`:

  | KV engine | primary stream | aggressor stream |
  |---|---|---|
  | `--kv-backend cpu` | the KV op on the CPU (`--pin physical` recommended) | GPU `sequential-read`/`random-read`, 64–256 MiB |
  | `--kv-backend gpu` | the KV op on the Vulkan device (`--vulkan-device 0`) | CPU `sequential-read`/`random-read`, 4 or 8 pinned threads |

  Both streams keep the same protocol (warm-up, repetitions), the same gates and the same
  reporting path; only the *metric* that represents the primary stream differs (`effective_bandwidth_gbps`
  for every memory-walking op, `latency_us_per_selection` for `topk`, which is one global
  ranking and has no meaningful bandwidth). The aggressor is sized so it cannot be
  cache-resident and its thread count is restricted to 4 or 8 so it competes with the GPU
  rather than starving it by occupying every core.
* **Verification is mandatory in KV mode.** Every KV pass is compared with the
  single-threaded reference; a mismatch aborts the run with exit code 5 before any
  `metadata.json` is written, and `contention.json` is therefore never produced for an
  unverified set. `contention.kv.reference_result` records the verdict for the passes that did
  run.

## 2. Controls

| Control | Implementation |
|---|---|
| Same workload definition | shared code path, shared `Config` snapshot (see §1) |
| CPU thread count | recorded (`contention.cpu.threads`), sweepable from the CLI |
| GPU workload parameters | recorded: workload, working set, stride, seed, warmup, repetitions |
| Both streams' protocol | `warmup` and `repetitions` are shared across streams by design; a mismatch is reported as a plan warning |
| Synchronisation | two gates, with measured wait/skew per condition (§3) |
| Execution order | randomised per set from a recorded seed; the realised order is written to `contention.json` |
| Repetition of the whole design | `--sets N` repeats the condition set; per-set ratios are reported, and their spread *is* the run-to-run variability |
| Cooldown | configurable `--cooldown-ms`, recorded — but never used as evidence of a thermal steady state (§5) |
| Thermal / clock state | sampled before, at the measured-window start, after, and continuously during the window (§4) |
| Raw data | every repetition of every condition and every stream is kept in `raw.csv` |

## 3. Synchronisation (and a harness artefact it removed)

**The mechanism.** Two `StartGate` rendezvous points, each releasing the streams when both arrive:

1. `gate_warmup` — before the first repetition, i.e. before warm-up.
2. `gate_measured` — after warm-up, before the first **measured** repetition.

Within the CPU backend, each repetition is additionally aligned by a `std::barrier`, so worker
threads start together; the parent thread measures the same window without doing work.

**Why two gates, and what went wrong first.** With a single gate before the measured phase, the
GPU's setup (instance + device + pipeline + a 64 MiB zero-copy fill + a verification dispatch)
takes about **1.1 s** on this machine, while the CPU reaches the gate after ~8 ms of warm-up. The
CPU therefore idled for ~1.1 s *after* warming up and entered the measured window on a cold core.
The measured artefact was visible in the recorded clock: the CPU was at ~1.1 GHz (its policy
minimum) at the start of the concurrent measured window versus ~2.2 GHz in the CPU-only baseline.

Moving the first rendezvous *before* warm-up puts that idle period where it does not matter: the
CPU waits, then warms up immediately before measuring. The second gate then only has to absorb the
difference in warm-up duration (tens of milliseconds), which is recorded.

**What is recorded** (per condition, in `metadata.json` → `contention.synchronisation`):

| Field | Meaning |
|---|---|
| `mechanism` | the two-gate description above |
| `warmup_wait_us` | how long the earlier stream waited before warm-up (backend setup imbalance) |
| `measured_skew_us` | spread of arrivals at the measured gate (how simultaneously the measured windows started) |

These are *harness* numbers. If `warmup_wait_us` is large, the streams' setup costs differ — that
is worth knowing but is not interference. `measured_skew_us` is the alignment quality of the
windows being compared; in the saved sample it is a few hundred microseconds against ~5 ms measured
windows, and it is reported next to the ratios rather than assumed negligible.

## 4. Clocks, temperature, energy

All of the following are read from sysfs as an unprivileged user on the reference machine; every
field is optional and unreadable sensors stay "unknown" (never estimated).

| Quantity | Source | When |
|---|---|---|
| CPU frequency | `/sys/.../cpufreq/policy0/scaling_cur_freq` | before, at measured start, **continuously (~2 ms) during the window**, after |
| iGPU clock (`sclk`, `mclk`) | `/sys/class/drm/card*/device/pp_dpm_sclk` | same |
| CPU temperature | `k10temp` (`Tctl`) or the platform's `CPU` label | before, at measured start, after |
| GPU temperature / power | `amdgpu` hwmon (`edge`, `power1_average`) | before, at measured start, after |
| GPU busy | `gpu_busy_percent` | before, at measured start, after |
| Package energy | RAPL `energy_uj` (wrap-handled) | before and after → joules per condition |

**Clock accounting.** A throughput ratio alone cannot tell "this stream got less memory" from
"this stream ran at a lower clock". The report therefore decomposes:

```
clock_ratio               = cpu_freq_during_concurrent / cpu_freq_during_cpu_only
clock_expected_slowdown   = 1 / clock_ratio
unexplained_slowdown      = observed_slowdown / clock_expected_slowdown
```

`unexplained_slowdown ≈ 1` means the measured clock change accounts for the observed change;
`> 1` means something else is also acting. This is a **first-order heuristic, not a model**: a
memory-bound stream does not scale linearly with frequency, so it bounds an explanation rather
than proving one. It is the difference between "we noticed a 2× slowdown" and "we noticed a 2×
slowdown and measured that the clock moved by 1.4×".

**Energy** is reported per condition as RAPL package joules over the whole condition, including
setup and verification. It is not a per-repetition energy and it is not idle-corrected.

**Cooldown vs thermal measurement.** `--cooldown-ms` is a rest period between conditions. It is
recorded, and the thermal samples before/after each condition are recorded, but the tool does not
claim a thermal steady state was reached. A fixed delay is not a thermal measurement; the samples
are what a reader should use to judge whether the machine drifted.

## 5. What the ratios mean

All per-set values are derived from the **medians of the measured aggregate rows**, and the Python
layer re-derives them from the raw per-repetition values with a seeded bootstrap CI.

| Quantity | Definition | Reading |
|---|---|---|
| `cpu_slowdown` | `cpu_baseline / cpu_concurrent` (throughput); `cpu_concurrent / cpu_baseline` for a latency workload | `>1` = slower under co-execution |
| `gpu_slowdown` | `gpu_baseline / gpu_concurrent` | `>1` = slower; `<1` = faster (see §7) |
| `combined_effective` | `cpu_concurrent + gpu_concurrent` | sum of *effective* rates; **not** DRAM controller bandwidth |
| `interference_ratio` | `combined_effective / (cpu_baseline + gpu_baseline)` | `1.0` = the streams share perfectly; `<1` = they interfere |
| `cpu_clock_ratio` | frequency during concurrent / during cpu-only | measured during the window |
| `cpu_unexplained_slowdown` | `cpu_slowdown / (1/clock_ratio)` | residual after the clock change |

For a latency workload (`pointer-chase`) there is no combined throughput: adding a latency in ns to
a bandwidth in GB/s is meaningless, so those fields are left undefined and the report says so.

**CPU and GPU count different bytes.** The CPU metric is `effective_bandwidth_gbps` over its
documented byte definition; the GPU reports `useful_word_bandwidth_gbps` (one 32-bit word per
node). `combined_effective` therefore sums two *effective* rates that each count useful bytes —
it is a bookkeeping total, not a hardware limit, and is never labelled DRAM bandwidth.

## 6. Correlation, causation, and what cannot be claimed

The tool reports **associations**: "when both streams ran together, the CPU stream's effective
rate was X and the CPU clock was Y". It does not report causes. Specifically:

* No DRAM-controller attribution. `amd_umc` / `amd_l3` / `amd_df` uncore counters are not available
  to an unprivileged process here (`perf_event_paranoid=2`, `dmesg_restrict=1`), so DRAM traffic,
  bank conflicts, and stall attribution are unknown. No number in the report is described as DRAM
  bandwidth.
* The clock decomposition narrows the space but is not causal proof: a lower clock and a shared
  memory path can act together, and a bandwidth-bound stream's rate is not linear in frequency.
* **Plausible non-exclusive explanations** for a residual slowdown (listed as hypotheses, none
  tested): DRAM/L3 capacity and bandwidth sharing with the iGPU; iGPU-internal traffic through the
  same controllers; CPU time consumed by GPU driver threads; DVFS interaction between the two
  engines on one package.
* **Selection/ordering effects** are mitigated (randomised order, sets, cooldown) but not
  eliminated: the machine also runs a desktop session and the iGPU competes with a compositor.
* A GPU stream that appears *faster* under CPU load must not be read as "the CPU helps the GPU".
  The measured explanation is usually the iGPU clock: `gpu_sclk` during the window is recorded, and
  it changes between conditions (see §7 and the sample data).
* One scenario is one machine, one kernel, one session. Nothing here generalises beyond
  `metadata.hardware`.

## 7. Interpreting a GPU slowdown below 1.0

In the saved sample the GPU stream is sometimes ~5–10 % *faster* while the CPU is busy. Recorded
`gpu_sclk_at_measured_start_mhz` and the per-condition `clocks_during_measured_window` block show
the iGPU clock changing between conditions; a clock difference is a sufficient explanation for a
rate difference of that size, so the report does not call it either "interference" or "speedup".
The rule is: **check the recorded clocks before interpreting a ratio smaller than the clock
ratio** — and if the clocks differ, say so next to the number.

## 8. Outliers: never dropped from the data

* `raw.csv` contains **every** measured repetition of every condition, and `summary.csv` summarises
  all of them. Nothing is removed, trimmed, or winsorised.
* `summary.csv` reports `outliers` = the count outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`, plus
  `min`/`max`/`stdev`/`cv` so a reader can see the shape without a plot.
* A **secondary** robust analysis is available and clearly separated:

  ```sh
  python -m uma_membench contention-summary results/contention/<scenario> --robust
  ```

  This writes `contention-ratios-analysis.csv` with the IQR rule named in an `outlier_rule` column
  and `outliers.excluded=true` in `contention-analysis.json`. The rule is: exclude samples outside
  `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`, applied only to that derived table, with fewer than 4 samples
  per group resulting in no exclusion. Raw files are never modified, and both tables can always be
  produced from the same run.

## 9. Reference results (saved sample)

`samples/contention/` holds a real, unedited run of this matrix. Reference machine: Ryzen 7 250
(8C/16T), Radeon 780M (RADV), Fedora 44 / kernel 7.3.3, governor `powersave`, EPP
`balance_performance`, 3 warm-up + 10 measured repetitions, 800 ms cooldown, randomised order.

CPU sequential read (64 MiB) vs GPU line-sequential read (64 MiB), 4 CPU threads, 2 sets:

| set | cpu alone | cpu concurrent | cpu slowdown (95 % CI) | gpu alone | gpu concurrent | gpu slowdown | interference | clock ratio | unexplained |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 24.85 GB/s | 12.27 GB/s | 2.03 (1.97–2.26) | 2.30 GB/s | 2.50 GB/s | 0.92 | 0.54 | 0.62 | 1.25 |
| 1 | 25.02 GB/s | 12.11 GB/s | 2.07 (1.98–2.22) | 2.34 GB/s | 2.33 GB/s | 1.01 | 0.53 | 0.56 | 1.16 |

Read that as: *with both streams running, the CPU stream's effective rate was about half its
solo rate, the GPU's was within ±10 %, the combined effective rate was ~54 % of the sum of the
solo rates, and the CPU clock was 0.56–0.62× its solo value during the window — so the clock
change accounts for a slowdown of ~1.6–1.8×, leaving ~1.2× unexplained by clock alone.* No DRAM
claim is made.

Across the whole matrix (`samples/contention/matrix.csv`):

| scenario | cpu workload | gpu workload | threads | cpu slowdown | clock ratio | unexplained | interference |
|---|---|---|---|---|---|---|---|
| latency-cpu__seq-gpu | pointer-chase | strided-read | 1 | 1.008 | 1.05 | 1.05 | n/a (latency) |
| random-cpu__seq-gpu | random-read | strided-read | 4 | 2.18 | 1.11 | 2.42 | 0.41 |
| seq-cpu__random-gpu | sequential-read | random-read | 4 | 2.27 | 0.88 | 1.99 | 0.45 |
| threads1-seq-cpu__seq-gpu | sequential-read | strided-read | 1 | 1.98 | 0.84 | 1.66 | 0.54 |
| threads4-seq-cpu__seq-gpu | sequential-read | strided-read | 4 | 2.05 | 0.59 | 1.20 | 0.54 |
| threads4-seq-cpu__seq-gpu-16MiB | sequential-read | strided-read | 4 | 2.05 | 0.60 | 1.23 | 0.50 |
| threads4-seq-cpu__seq-gpu-256MiB | sequential-read | strided-read | 4 | 2.06 | 0.68 | 1.39 | 0.55 |
| threads8-seq-cpu__seq-gpu | sequential-read | strided-read | 8 | 2.15 | 0.80 | 1.71 | 0.51 |

Observations that the data supports, with their limits:

* The CPU throughput stream lost ~half its effective rate under GPU load in every throughput
  scenario, with or without random access on either side, from 1 to 8 CPU threads, and for both
  GPU working-set sizes.
* A **latency** stream (single dependent-load chain) was essentially unaffected (1.008, and the
  clock ratio was ≥ 1). Throughput and latency respond differently — which is exactly why both are
  reported and why "interference" is not one number.
* The measured clock change explains a large part but not all of the throughput loss; the residual
  is reported as unexplained rather than assigned a cause.
* The `clock ratio > 1` rows (random-read scenario, latency scenario) show that the clock does not
  always move down; a slowdown there cannot be blamed on frequency, and equally a *speedup* cannot
  be credited to contention.

## 10. Reproduction

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo && ninja -C build

# one scenario, exactly as documented
./build/uma-bench contention --cpu-workload sequential-read --cpu-size 64MiB --threads 4 \
    --gpu-workload strided-read --gpu-size 64MiB --gpu-stride 8B \
    --warmup 3 --repetitions 10 --sets 2 --cooldown-ms 800 --order-seed 11 \
    --scenario seq-cpu__seq-gpu --out results/contention

# the whole matrix used for the table above
./scripts/contention_matrix.sh ./build/uma-bench samples/contention

# analysis
PYTHONPATH=python python3 -m uma_membench contention-summary samples/contention/threads4-seq-cpu__seq-gpu
PYTHONPATH=python python3 -m uma_membench contention-summary samples/contention/threads4-seq-cpu__seq-gpu --robust
PYTHONPATH=python python3 -m uma_membench contention-matrix  samples/contention --out-png matrix.png
PYTHONPATH=python python3 -m uma_membench contention-plot    samples/contention/threads4-seq-cpu__seq-gpu \
    --kind ratios --out ratios.png
```

Contention configs live in `experiments/contention_*.conf` and accept the same keys as the CLI
flags (`cpu_*`, `gpu_*`, `threads`, `sets`, `cooldown_ms`, `order_seed`, `scenario`, `out`, …).

## 11. A KV operation under contention (M6)

| Question | What is measured | What is *not* claimed |
|---|---|---|
| Does a KV operation lose bandwidth when another engine streams memory? | the same op, same geometry, isolated vs concurrent; slowdown with 95 % bootstrap CI over the sets | no DRAM-controller attribution, no "which resource" claim |
| Is the loss a clock effect? | `clock_expected_slowdown` from the clocks sampled *during* the window, `unexplained_slowdown = observed / expected` | the decomposition is first-order; for a GPU primary stream it uses `pp_dpm_sclk`, a clock, not a throughput |
| Does the effect depend on the working set? | cache-fit (1024 tokens) vs DRAM-bound (16384 tokens) points in `scripts/kv_contention_matrix.sh` | no interpolation between measured points |
| Does the effect depend on selectivity? | 5 % and 25 % selection points | a real attention trace (§ "KV workloads are synthetic") |

Reading a KV-contention row: `primary_stream` says which stream the slowdown belongs to
(`cpu-kv:scan`, `gpu-kv:gather`, ...), `primary_slowdown >= 1` means slower than alone, and
`secondary_slowdown` is the aggressor's own slowdown over the same window. A concurrent
condition where the primary stream is faster than alone is reported as-is and is not
"corrected": it means the clocks moved (see §7), which is exactly what the clock columns exist
to expose.

## 12. Limitations

1. **No PMU counters** → no DRAM traffic, no stall attribution, no bank/row-buffer analysis.
   Everything about *why* a stream slowed is out of reach; only rates, clocks and temperatures are
   measured.
2. **One process, one GPU queue.** CPU and GPU work is released by a gate; there is no
   fine-grained interleaving control, and the GPU runs as one command queue.
3. **GPU kernels are read-only** (`strided-read`, `sequential-read`, `random-read`). There is no
   GPU write/copy/rmw contention scenario yet.
4. **GPU clock and power are coarse**: `pp_dpm_sclk` reports the current DPM level, not an average
   over the dispatch; sampling is ~2 ms.
5. **Energy includes setup** and is package-level (RAPL), not per-engine.
6. **Measured-window alignment is sub-millisecond, not exact** (`measured_skew_us` is recorded;
   with ~5 ms windows it is a few percent and is stated, not hidden).
7. **Baseline co-tenancy**: the CPU-only baseline runs while the iGPU is idle but the desktop
   compositor still exists; "alone" means "this tool alone", not a bare machine.
8. **No NUMA dimension** (single node on this platform) and no SMT-pinning control.
