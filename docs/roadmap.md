# Roadmap

Milestones are ordered by *what makes a result trustworthy*, then by *what expands coverage*.
Each item states the problem, the intended design, and how it would be validated — so nothing here
is a wish list that silently becomes a claim.

M0 is the current state: engine, schema, both backends, analysis, tests.

---

## M0 — Skeleton (done)

| Item | Evidence |
|---|---|
| C++20 engine, CMake/Ninja, explicit `-march`, CPU-only build path | `ctest` green, `UMB_ENABLE_VULKAN=OFF` builds |
| CPU backend: stream read/write/copy, pointer-chase latency, N threads | measured sweep in `results/` |
| Vulkan compute backend with runtime probing + workload guard | RADV 780M stream_read run; `stream_copy` on GPU rejected |
| JSON metadata + CSV raw + CSV summary, atomic, completion-marked | schema documented; `verify` cross-check passes |
| Python analysis (`summary`, `verify`, `list`, `show`, `plot`) | unittest suite; three plot kinds generated |
| Hardware discovery from sysfs/proc, never fatal | `--print-hardware` output |

Known gaps carried forward: one GPU workload, wall-clock-only timing, no pinning, no
cache-line-granular GPU accounting.

---

## M1 — CPU memory engine (done)

Delivered: eight CPU workloads (`sequential_read/write/rmw`, `strided_read/write`,
`random_read/write`, `pointer_chase`), configurable sizes/threads/strides/seeds, warm-up, ≥10
measured repetitions with per-repetition raw rows, separated setup/verification phases, per-run
correctness verification, a safe memory budget, working-set sweeps (explicit and cache-derived),
and the `uma-bench cpu` CLI.

Two findings from this milestone that are now documented rather than assumed
(`docs/experiment_methodology.md` §5–6):

* A single-accumulator read loop is add-chain bound at ~1 load/cycle and produces a *flat* ~24 GB/s
  line for every working set, including L1-resident data. Four independent accumulators (recorded
  via `--accumulators`) make cache-resident sizes respond to residency (32 KiB: 84 → 97 GB/s)
  while leaving the DRAM point unchanged. `--accumulators 1` is kept as the control.
* Repetitions shorter than ~0.1 ms are DVFS-dominated: the same 32 KiB experiment produced medians
  of 38.5 and 96.7 GB/s at cv ≈ 0.4. `inner_passes` now targets ≥8×10⁶ element visits per
  repetition, which brought the same point to cv = 0.006.

## M2 — Concurrent CPU+GPU contention (done)

Delivered: three-condition sets (`cpu_only`, `gpu_only` when a GPU is verified, `concurrent`) with
identical workload definitions, a two-point start gate with measured wait/skew, per-row backend in
`raw.csv`, randomised execution order with a recorded seed, repeated sets, configurable cooldown,
thermal/clock/energy sampling (including ~2 ms clock sampling across the measured window), RAPL
energy per condition, derived slowdown / combined-effective / interference ratios with a clock
accounting decomposition, CSV + JSON reports, Python analysis with bootstrap CIs and a documented
outlier policy, and a GPU `random_read` kernel (permutation index buffer) so CPU-sequential vs
GPU-random is measurable.

Findings that shaped it (`docs/contention_methodology.md` §3):
* A single gate before the measured phase let the CPU idle ~1.1 s while the GPU finished setup,
  and the recorded clock showed the CPU entering the window at ~1.1 GHz instead of ~2.2 GHz — a
  harness artefact that would have read as interference. Fixed with a gate before warm-up as well.
* A GPU "speedup" under CPU load turned out to coincide with a higher iGPU clock, which is why the
  clocks are sampled during the window and reported next to every ratio.

## M1.1 — Measurement quality (next)

The instrument is worth more than more workloads: every number still carries some unexplained
variance.

| # | Item | Design | Validation |
|---|---|---|---|
| 1.1 | ~~CPU affinity pinning~~ | done in M4.3 (`--pin none\|physical\|compact`, requested + observed CPUs in `metadata.cpu_pin`); a per-repetition `cpu_id` raw column is still absent | — |
| 1.2 | Invalid-run guard | refuse (exit 2) when `elapsed_ms < 0.01` unless `allow_short_run = true` — the `inner_passes` target makes this rare but not impossible | unit test with a deliberately tiny working set |
| 1.3 | Crash-safe raw output | append rows to `raw.csv` per repetition, finalised at the end | kill -9 mid-run, then rerun `verify` on the partial file (must fail cleanly) |
| 1.4 | GPU timestamp queries | `vkCmdWriteTimestamp` before/after dispatch with a calibrated `timestampPeriod`; report `gpu_kernel_ms` next to `elapsed_ms` | compare both windows on a 256 MiB dispatch; document the delta |
| 1.8 | Cycle timing (optional) | `rdtsc` with a one-time calibration against `steady_clock`, recorded per run | compare ns and cycles across a sweep; document when they diverge |
| 1.5 | THP A/B knob | `thp = advise\|never` per run (`madvise`) | 4 MiB and 64 MiB latency/bandwidth pairs |
| 1.6 | Frequency sampling | sample `scaling_cur_freq` around each repetition (no privileges needed) | store `min/max` alongside `elapsed_ms`; show correlation with outliers |
| 1.7 | Non-static timer resolution probe | measure `steady_clock` read overhead and record it in metadata | constant, cheap, makes the 1.2 rule defensible |

Deliberately **not** in M1: `perf_event` counters. `perf_event_paranoid=2` on the reference machine
blocks the uncore PMUs (`amd_umc`, `amd_l3`, `amd_df`) that would make bandwidth counters
meaningful, and `dmesg_restrict=1` plus the 8 MiB `memlock` limit mean a privileged helper is
required. A privileged path would be documented as such, with a degraded non-root mode — never
silently approximated.

## M4 — CPU KV hardening, pinning & break-even sweeps (done, SPEC_M4_M5.md)

Delivered: (M4.1) microarchitecture corrected to **Zen 4 Hawk Point** (family 19h / model 0x75, so
GCC's `znver4` mapping is accurate) across the docs, and MIT `LICENSE` added; (M4.2) audited why
FP16 kernels were conversion-bound (only scalar `vcvtph2ps %xmm` in the disassembly) and added an
`#if __F16C__ && __AVX2__` decode path using `_mm256_cvtph_ps` + `_mm256_fmadd_ps`, exposed as
`--fp16-conv auto|f16c|scalar` and recorded as `metadata.kv.fp16_conv` — `scoring` went from
**5.6 → 23.6 GB/s** with the scalar reference untouched; (M4.3) `--pin none|physical|compact` on
`cpu`, `kv` and `contention`, applied inside each worker before the warm-up barrier, with
`metadata.cpu_pin.{policy,source,requested,observed}`; (M4.4) `--sweep-tokens`,
`--sweep-selectivity`, `--selectivity` and `<out>/kv-sweep-summary.csv`, plus
`scripts/kv_cpu_sweep.sh`.

Gate evidence: `ctest` 117 cases (was 101) + analysis pipeline; disassembly shows 8-wide
`vcvtph2ps %ymm` and a `vfmadd` in the scoring loop; scalar and F16C modes each validate against
their reference (5.62 vs 23.64 GB/s on the 256 MiB profile with `--pin physical`).

## M5 — Vulkan KV kernels, dispatch split & GPU roofline (done)

Implemented and verified:

* **M5.1 — device-side timestamps and the dispatch split (done).** Query pool
  (`VK_QUERY_TYPE_TIMESTAMP`, 2 queries per repetition), `timestampPeriod` and the compute queue
  family's `timestampValidBits` read from the device and recorded in `metadata.gpu`; every timed
  GPU repetition now reports `e2e_ms` (host, submit→fence), `kernel_ms` (device timestamps),
  `transfer_ms` (0.0 zero-copy) and `dispatch_overhead_ms`, plus `kernel_bandwidth_gbps`.
  New `--workload empty-dispatch` (`shaders/noop.comp`, 1 workgroup) calibrates `T_dispatch_min`.

  Measured on this machine: `T_dispatch_min ≈ 0.061 ms` e2e for a null kernel (kernel itself
  0.0015 ms), while a 256 MiB strided read shows kernel 39.1 ms / e2e 40.0 ms. The *difference*
  (`dispatch_overhead_ms`) is 0.060 ms for the null kernel but a median 0.38 ms for the large
  dispatch — i.e. submit cost is **not** a constant, which is exactly the quantity the split was
  added to expose. Earlier GPU numbers in this repository were submit-dominated and understated
  device throughput; `kernel_bandwidth_gbps` is now the device-side figure.

* **M5.2 — `--gpu-memory zero-copy|staged` (done).** Staged mode uses device-local operands plus
  host-coherent staging buffers, times `vkCmdCopyBuffer` H2D before and D2H after the dispatch with
  a 4-query timestamp pool, and reports `transfer_ms` inside `e2e_ms`. `metadata.gpu` records
  `memory_mode`, `memory_type_flags` and `heap_index`. A compute to transfer barrier guards the read
  after the dispatch (without it the first staged run verified a stale sink).
* **M5.3 — Vulkan KV kernels (done).** `shaders/kv_{scan,scoring,gather,compact,quant}.comp`
  (GLSL 450, `unpackHalf2x16` on uint buffers, shared-memory reductions, no subgroup assumption),
  driven by `src/kv/kv_vulkan.cpp` via `uma-bench kv --backend vulkan`. Every GPU op is checked
  against the single-threaded CPU reference before metadata is written: exact for scan/gather/
  compact, tolerance-based for scoring and quant with at most 1 LSB on the int8 intermediate.
  `topk` and `metadata` are refused on the Vulkan backend with exit code 3, never faked.
* **M5.4 — GPU roofline (done).** `scripts/gpu_baseline.sh` measures `B_gpu_peak` and
  `T_dispatch_min` and records that `F_gpu_peak` is not calibrated (so the roofline uses the memory
  term only); `analysis/umb_analysis/roofline.py` computes `T_roofline_ms`, `T_roofline_total_ms`,
  `eta_gpu` and `eta_kernel`, writes `kv_cpu_vs_gpu_roofline.csv` plus a vector-PDF breakeven
  figure; `analysis/tests/test_roofline.py` covers the required properties.

### Review follow-up (ponytail-review of 29771c4) — all 10 findings fixed

| # | Finding | Fix |
|---|---|---|
| 1 | A failed verification still wrote `metadata.json` stamped `complete` | the KV driver now throws before `write_results`, so a mismatch leaves no artefact (matches `docs/result_schema.md` §5.3) |
| 2 | `kv_scoring`/`kv_quant` dispatched one workgroup per block with no device-limit check | `pick_compute_device` records `maxComputeWorkGroupCount[0]`; a too-large geometry fails with the required/allowed counts and points at `--backend cpu` |
| 3 | `transfer_ms = -1` on devices without timestamps | zero-copy always reports `0.0`; the `-1` sentinel can no longer reach the CSV |
| 4 | `--vulkan-device` ignored by `kv --backend vulkan` | `kv::Spec::vulkan_device_index` + CLI flag; explicit indices are honoured and a missing index fails loudly |
| 5 | `verify_gpu_against_reference` had no test | three new cases: matching pass accepted for all five op classes, corruption caught for exact/tolerance classes, and the ±1 LSB rule pinned (1 LSB accepted, 3 rejected) |
| 6 | GPU quant recomputed its host-side error per repetition | measured once after the pass and reused for every emitted row |
| 7 | Vulkan setup duplicated in `kv_vulkan.cpp` and `vulkan_backend.cpp` | new `src/vulkan_common.{h,cpp}` owns device ranking, the explicit-index rule, `find_memory_type` and the flags string; both callers use it (net −120 lines) |
| 8 | `kv_quant` silently dropped elements when a block was not a multiple of four | `validate()` rejects such geometries with the element count in the message |
| 9 | KV device allocation had no heap pre-flight | the executor sums operand + staging bytes and fails with all three numbers before allocating (the "one staging buffer" part of the finding was wrong: staged mode doubles memory by design, so only the diagnosis was fixed) |
| 10 | `metric_label` parameter never read | deleted, with both call sites |

Verification after the fixes: 0 warnings (with and without Vulkan), `ctest` 2/2 in both builds,
123 C++ cases (was 119), 30 pytest cases, 19 stdlib cases, and all ten gate runs (5 ops × 2 memory
modes) still `verify: match`, exit 0. `B_gpu_peak` 40.5 GB/s, `T_dispatch_min` 0.0595 ms
(re-measured).

### M5 gate outcome

| Criterion | Result |
|---|---|
| 5 Vulkan KV ops verified in both memory modes | pass: `verify: match`, exit 0 for scan/scoring/gather/compact/quant in zero-copy and staged |
| scan kernel bandwidth at least 75 % of `B_gpu_peak` at 256 MiB | pass, but circular: 100 % because `B_gpu_peak` is the fastest coalesced streaming read, which today is `kv_scan` itself (40.7 GB/s; the memtouch read reaches 34.1). Read as "as fast as the fastest streaming read we can build", not as a hardware fraction |
| zero-copy `e2e - kernel` matches `T_dispatch_min` within 25 % | NOT MET, documented: 0.128 ms for the 256 MiB scan vs `T_dispatch_min` 0.062 ms (2.1x). Submit cost grows with dispatch size (0.06 / 0.13 / 0.38 ms for null / 256 MiB scan / 256 MiB memtouch), so one floor does not describe it |
| staged `transfer_ms` > 0 and e2e > zero-copy at 256 MiB | pass: scan 16.11 ms transfer (e2e 23.07 vs 6.76 ms), gather 17.62 ms transfer (e2e 18.64 vs 0.82 ms) |
| all C++ and Python tests pass | pass: 119 C++ cases (ctest 2/2), 30 pytest cases, 19 stdlib reader cases |

## M5b — Validity audit (done)

Independent audit of the repository against 16 failure modes, with severity, location, distortion
and correction for each finding: `docs/research_validity_audit.md`. Fixed with regression tests:
non-coherent Vulkan mapped-memory flush/invalidate (critical), worker-exception barrier deadlock
(high, now one shared harness in `src/parallel_reps.h`), GPU byte-counting rule in metadata (high),
atomic optimisation sink (medium), per-run thermal/clock recording (medium), matched-configuration
backend comparison (medium), counted-byte notes in interference rows (medium), complete
reproduction commands + recorded `sets` (low).

Open items carried into the roadmap: aggregate chase hop count (2.1), KV block padding (6.2),
XOR-fold strength (10.3), `repetitions >= 2` (13.1), strided block-order tail (9.2), coverage-plot
axis (14.2).

## M4 — Research analysis pipeline (done)

Delivered: `analysis/analyze.py` (pandas + matplotlib) → Markdown report, `summary.json`,
5 CSV tables and 10 PNG figures, covering working-set/stride/thread sweeps, sequential-vs-random,
CPU/GPU/concurrent throughput, interference, KV operations, run-to-run variability and a
coverage matrix. Statistics are recomputed from raw measured rows (setup/verification excluded,
outliers counted not removed); experiments are grouped by a hardware+software provenance key and
never mixed; every analysis is produced or reported as *insufficient data* with a reason; figure
series vary exactly one configuration field; synthetic datasets are excluded by default and
banner-flagged when included. Tests: 20 unit/integration tests plus a CTest end-to-end run on the
labelled synthetic dataset.

## M3 — KV workload model (done)

Delivered: seven KV-shaped operations (`scan`, `scoring`, `topk`, `gather`, `compact`, `quant`,
`metadata`) over a synthetic pool with an explicitly documented layout; fp32 + fp16 *storage* (with
bf16/fp8/int8-storage rejected explicitly); per-operation traffic accounting that distinguishes
useful bytes from total traffic; allocation/init/reference/verify reported in separate phases;
per-run reference validation (XOR folds, bitwise scores, index arrays, `memcmp`, int8 intermediate);
deterministic top-k with a documented tie rule and NaN rejection; a minimal JSON reader for workload
profiles; four checked-in profiles; a Python report with plots; and 5 new test files.

Findings (documented in `docs/kv_workload_model.md` §9–11):
* `block_scoring` on fp16 storage is conversion-bound: 5.5 GB/s versus 22.2 GB/s for fp32 at
  identical element counts, i.e. the scalar binary16→float32 conversion (~1 element/cycle) is the
  limit, not memory. Vectorized conversion is the next step; until then the number must not be read
  as a memory rate.
* A single-accumulator sum-of-squares made the same op measure add latency; four lanes plus the
  F16C conversion instruction raised it from 3.2 to 5.7 GB/s while leaving scan (23 GB/s) unchanged,
  which is the check that the change did not inflate a memory-bound result.

## M2 — Workload coverage

| # | Item | Notes |
|---|---|---|
| 2.1 | ~~Stride as a first-class sweep dimension~~ | done in M1 (`--stride`, and `strided_*` vs `sequential_*` are distinct workloads) |
| 2.2 | GPU write/copy kernels | parity with the CPU backend; the GPU currently implements read kernels (`strided_read`, `sequential_read`, `random_read`) |
| 2.9 | RMW variants (atomic add, dependent chain add) | separates store-buffer effects from read-modify-write ordering |
| 2.10 | GPU-side concurrency within a stream | several queues / dispatch sizes instead of one queue, to test whether the GPU-side interference scales with occupancy |
| 4.7 | ~~Vectorized FP16 conversion~~ | done in M4.2 (`--fp16-conv f16c`, 5.6 → 23.6 GB/s) |
| 4.8 | Real KV traces | validate the synthetic model against a recorded attention access pattern before any claim about real-model behaviour |
| 6.1 | Dedicated peak-bandwidth kernel | `B_gpu_peak` is currently the fastest coalesced read we can build (which is `kv_scan`), so the "75 % of peak" check is circular; a pure copy/read kernel would make it a real fraction |
| 6.2 | GPU topk/metadata | refused by design in M5 (latency/metadata bound); would need a documented, oracle-verified reference shader first |
| 6.3 | FLOP-peak calibration | no FMA micro-shader yet, so the roofline's compute term is reported unavailable rather than estimated |
| 6.4 | Submit-cost model | `dispatch_overhead_ms` grows with dispatch size (0.06–0.38 ms here); a per-size calibration would replace the single `T_dispatch_min` floor |
| 5.2 | Warn below 5 measured repetitions | audit 13.1: `repetitions >= 2` currently passes; a stdev from two samples is not a spread |
| 5.3 | Index-mixed KV fold | audit 10.3: strengthens `scan`/`metadata` verification against a slot visited twice |
| 5.4 | Exact aggregate chase latency | audit 2.1: divide by the maximum per-thread hop count |
| 5.1 | Multi-machine report merging | the pipeline refuses to mix provenance groups; a deliberate "compare two machines" view (with the difference stated) would be a separate, explicit analysis |
| 2.3 | Cache-line-granular GPU reads | read `uvec4` per node so `useful == traffic` at ≥ 16 B steps; report both metrics during the transition |
| 2.4 | Read/write mix | `mix_ratio` parameter and a `stream_mixed` workload (RFO effects become measurable rather than argued about) |
| 2.5 | Software prefetch variants | `prefetch_distance = 0\|N` on the streaming loop |
| 2.6 | ~~Random-order streaming~~ | done in M1 (`random_read`/`random_write`, exact counted bytes via a permutation) |
| 2.7 | Thread-count *sweep flag* | sizes/stride are sweepable; a thread-count sweep is still manual (`--threads N` per run) |
| 2.8 | Verification for every workload | extend the host/GPU fold check to write and copy kernels |

## M3 — UMA-specific experiments (the reason this project exists)

| # | Item | Design sketch |
|---|---|---|
| 3.1 | Carveout vs GTT sizing | record the split (already in metadata) and pair it with a bandwidth probe below/above the carveout; the split itself is a measurable variable |
| 3.2 | Zero-copy vs staged transfer | a `staging` mode using `HOST_VISIBLE` (non-device-local) + explicit copy, to quantify what the UMA mapping actually buys on this device |
| 3.3 | ~~Concurrent CPU+GPU contention~~ | done in M2 (three conditions, shared gates, ratios) |
| 3.4 | Bandwidth partitioning | CPU thread count × GPU dispatch size matrix (`steady-state` degradation, not best-case) |
| 3.5 | Page granularity effects | 4 KiB vs 2 MiB mapping granularity for the GPU window (THP interaction) |
| 3.6 | Power/thermal envelope | partially done in M2 (RAPL joules per condition, GPU power, temperatures); still missing J/byte normalisation and a per-engine split |

Validation for 3.3–3.4 needs care: contention results must be reported as *differences between
recorded configurations*, never as absolute promises.

## M4 — KV-cache workloads

| # | Item | Notes |
|---|---|---|
| 4.0 | ~~KV workload model~~ | done in M3 (`kv` subcommand, 7 operations, validated) |
| 4.1 | Paged KV gather | page-table indirection over 4 KiB pages of FP16 keys/values; bandwidth and latency under fragmentation |
| 4.2 | Head-dim gathers | 64/128-element rows, i.e. 128 B / 256 B — deliberately cache-line-adjacent sizes |
| 4.3 | Batched decode simulation | 1–64 sequences × 1 token, measuring effective bytes/token |
| 4.4 | Cache-size sweep | working set vs residency, using the existing sweep machinery |
| 4.5 | Eviction/replacement patterns | LRU-ish reuse distances vs the pure random chase, to quantify the gap between our worst case and a real workload |
| 4.6 | GPU-side KV gather | the same access pattern as a Vulkan kernel, including a cache-line-granular variant |

## M5 — Near-memory computing research

| # | Item | Notes |
|---|---|---|
| 5.1 | LDS-resident kernels | sweep workgroup size and 64 KiB LDS usage on the 780M; measure the LDS/global crossover |
| 5.2 | `VK_KHR_cooperative_matrix` path | confirmed present (report §5.3): matrix bandwidth vs plain loads |
| 5.3 | Compute-intensity sweep | ops/byte ladder to locate the crossover from memory- to compute-bound |
| 5.4 | On-die reduction patterns | subgroup reductions vs atomics for the fold, measured rather than assumed |

True near-memory/analog devices are out of scope: nothing on this machine can execute them, and
simulation results would need their own validation methodology before being published here.

## Cross-cutting

| Item | Status / requirement |
|---|---|
| CI matrix (CPU-only build, with-Vulkan build, clang build) | not set up; clang is not installed on the reference machine (repo has 22.1.8) |
| Licence | MIT, in `LICENSE` (added in M4.1) |
| Packaging (distro package, wheel for the Python module) | not started; `python/pyproject.toml` exists |
| Dataset publication | a run directory is self-describing; a `docs/publishing.md` with a manifest/tarball convention is needed |
| Schema golden test | pin `metadata.json`/`raw.csv` byte-for-byte for a fixed config |
| Config parser fuzzing | the parser is small but is the only untrusted-input surface |
| Multi-machine result merging | `verify` works per directory; a `merge` subcommand would need a cross-machine comparability policy first |
| Windows/macOS | out of scope; the hardware discovery is Linux-specific by design |

## Explicitly rejected (with reasons)

| Option | Why not |
|---|---|
| ROCm/HIP backend | Not installed; gfx1103 support unverified (report §5.1). Shipping an unexecutable code path would violate the project's own rule. Revisit only after `rocminfo` + a working HIP kernel are verified on the target machine. |
| OpenCL backend | Zero platforms available (report §5.2); `mesa-libOpenCL` would add a runtime that still cannot be verified against RADV here. |
| NPU (XDNA) backend | `/dev/accel/accel0` exists, but no user-space toolchain was verified. Discovery is recorded; execution is not claimed. |
| `-march=native` as default | Not reproducible across machines: the resulting code depends on the build host (report §6). On this Zen 4 part it resolves to the correct `znver4`. |
| `perf`-based bandwidth counters in default mode | Blocked by `perf_event_paranoid=2`; would require a root helper. |
| Hard-coded cache sizes / peak bandwidth tables | Fabrication. All hardware facts are discovered or recorded as unknown. |
| JSON config input | Would need a hand-written parser in the measurement path or a third-party dependency. Line-oriented config + JSON output was chosen instead. |

## Ordering rationale

1. **M1 before M2/M3.** More workloads computed from a noisy clock with unpinned threads produce
   more numbers, not more knowledge. The 4 MiB latency point (`cv = 0.30`) is the concrete
   motivation.
2. **M3 before M4.** The UMA contention question is the project's differentiator; KV-cache
   workloads are a special case of the access patterns M2/M3 will already provide.
3. **M5 last.** Near-memory experiments need a stable, low-variance instrument to be meaningful.

## M6 — KV operations under UMA contention (done)

Delivered: a KV primary stream inside the contention engine. `uma-bench contention --kv-op
<op> --kv-backend cpu|gpu` runs any of the 7 CPU KV ops (or 5 GPU KV ops) against a
sustained aggressor on the other engine of the same die — a sequential/random GPU read of
64–256 MiB when the KV stream is on the CPU, a pinned 4/8-thread CPU sequential/random read
when it is on the GPU. The condition set is `primary_only` / `aggressor_only` /
`concurrent`, randomised per set (`--order-seed`), repeated (`--sets >= 3`), with a recorded
cooldown, the two `StartGate` rendezvous (`warmup_wait_us`, `measured_skew_us`), 2 ms clock
sampling, RAPL energy and the clock decomposition (`clock_expected_slowdown`,
`unexplained_slowdown`) — the same machinery as the M2 CPU-vs-GPU mode, now shared by one
reporting path (`stream_roles`, primary/secondary columns).

* **Verification cannot be switched off.** Every KV pass is compared against the
  single-threaded reference; a mismatch throws `ErrorCode::Verification` and the run exits
  **5** before any `metadata.json` is written (`kv_stream_failure` preserves the code).
* The KV stream's own prepare/finalize rows are kept in the merged `raw.csv`, tagged with
  its backend, so allocation, reference cost and verification stay visible and excluded
  from the statistics.
* Schema: `metadata.schema.version` 1.5 → **1.6** (additive `metadata.contention.kv`
  block, `primary_stream`/`secondary_stream`), `contention.json` 1.0 → **1.1** (additive
  `stream_roles`, `kv_primary`, per-ratio `roles`, generic clock-decomposition fields), and
  `contention-ratios.csv` gains 13 appended columns; every pre-existing column keeps its
  meaning, so older datasets still load.

Findings that shaped it:
* A KV op on the GPU finishes its warm-up ~100× faster than a pinned 4-thread CPU
  aggressor, so the warm-up gate wait is large (recorded as `warmup_wait_us`). The measured
  windows still start together — the skew is a wait, not a misalignment — and the audit
  flags a >5 % clock drop between the isolated and concurrent conditions instead.
* Inside contention, `--kv-backend gpu` at 1024 tokens already shows the primary stream
  losing 1.5–1.75× of its bandwidth to a 4-thread CPU read, while the CPU aggressor loses
  ~0 % — the asymmetry an on-die fabric contention story has to explain.

Gate evidence: both builds 0 warnings, `ctest` 3/3 (128 C++ cases), 30 pytest cases at the
time of the change, and smoke runs of `kv:scan` (CPU) and `kv:scan` (GPU) with non-zero
slowdown and a valid clock decomposition.

## M7 — Parameterized Modeled NMC engine and IEEE CAL figures (done)

Delivered inside `analysis/umb_analysis/`:

* **`nmc_model.py`** — the model
  `T_nmc_ms(o) = T_launch_ms + max(total_bytes / (alpha_o · m_bw · B_host_peak), flops / F_nmc) · 1e3`
  over the documented grid (`m_bw` ∈ {2,4,8}, `T_launch` ∈ {1,5,20} µs, `alpha_o` = 1.0 for
  coalesced ops and {0.25,0.5,0.75} (plus the measured random/sequential anchor) for
  irregular ones, `F_nmc` ∈ {0.1,0.25}·`F_gpu_peak`). Every symbol is measured on this
  machine or an explicitly stated assumption; when `F_gpu_peak` is uncalibrated the compute
  term is reported unavailable rather than invented. Break-even `S*` (bytes, tokens, MiB)
  and `rho*` are solved in closed form from the two straight lines.
* **Boundary collapse** is a unit test: at `m_bw = 1, alpha = 1, T_launch = T_dispatch_min,
  B_host_peak = B_gpu_peak, F_nmc = F_gpu_peak` the model equals the M5 roofline's
  `T_roofline_total_ms` within 1e-9 for all 7 ops × 3 sizes × 3 selectivities.
* **`paper_figures.py`** — four vector PDFs at exactly 3.5 in (single) or 7.16 in (double)
  column width, 8 pt minimum font, Okabe-Ito palette, and a save path that *refuses* to ship
  any text that falls outside the canvas. Figures that lack data are skipped with a
  reason and record which experiments they used (or would have used).
* **`audit_paper_dataset.py`** — one command validates a dataset (verification, forbidden
  devices, duration sanity, `eta_gpu <= 1.05`, CV, >5 % clock drift) and writes
  `paper_audit.json` + `paper_summary.json` (headline metrics ready to cite), including a
  byte-identical regeneration check of the Modeled NMC tables.

Findings that shaped it:
* The GPU "peak" was measured at 256 MiB only, so a legitimate 64 MiB scan exceeded the
  roofline by 5.4 % and the audit flagged it. `scripts/gpu_baseline.sh` now takes the best
  of {64, 256} MiB for two coalesced readers and records every candidate
  (`b_gpu_peak 42.28 GB/s, T_dispatch_min 0.0594 ms` on this machine).
* `selected_blocks = round(rho · blocks)` makes the *achieved* selectivity depend on the
  block count (0.0498 at 256 tokens vs 0.0508 at 4096), which fragmented every sweep into
  one-point series. Selectivity is bucketed to two decimals for series identity while the
  exact achieved value stays in the metadata.
* Contended runs must be excluded from the isolated curves, or the contention effect
  becomes the slope of a line.
* `metadata.schema.version` had stayed at `"1.2"` since M2 while the documentation claimed
  1.5: the emitted version is now 1.6 and follows the documented history.
