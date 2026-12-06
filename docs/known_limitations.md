# Known limitations

What UMA-MemBench does **not** measure, cannot attribute, or computes from a definition rather than
from hardware. Every item states the consequence for a reader, and what would be needed to remove
it. Items marked *open* are also tracked in `docs/roadmap.md`; the audit that produced this list is
`docs/research_validity_audit.md`.

If a number in a report could be affected by an item below, the report must say so — the analysis
pipeline lists data-driven gaps automatically, and the methodological ones are repeated in every
generated report.

---

## 1. Measurement is effective-rate, never hardware traffic

* **What**: uncore PMU counters (`amd_umc`, `amd_l3`, `amd_df`) are unavailable to an unprivileged
  process on the reference machine (`perf_event_paranoid=2`, `dmesg_restrict=1`).
* **Consequence**: no DRAM traffic, no bank/row-buffer behaviour, no stall attribution, no "percent
  of peak bandwidth". Every rate is `counted_bytes / elapsed` with `counted_bytes` defined per
  workload (CPU: `elements × 8 B`, GPU: `nodes × 4 B`, KV: per operation).
* **Reader rule**: treat `effective_bandwidth_gbps` as a *useful-byte* rate. At `stride = 64 B` the
  hardware moves ~8× more data than is counted; `elapsed_ms` is always reported so the physical time
  is visible.
* **To remove**: a privileged helper that opens the uncore PMUs and records DRAM read/write bytes per
  run. Not implemented; the tool must degrade rather than invent.

## 2. Clocks and affinity are recorded, not controlled

* **What**: no frequency pinning (`cpupower`), no `mlock`, no NUMA policy, no thermal steady state.
  Thread affinity is available since M4.3 (`--pin`), but off by default.
* **Consequence**: run-to-run variation is real (`cv` is reported for every statistic) and a
  cross-run comparison carries clock differences. Since the audit, every run records
  `metadata.thermal.{before,after}` (CPU/iGPU frequency, temperatures, package energy) and contention
  runs sample clocks across the measured window.
* **Reader rule**: check `thermal.before.cpu_freq_mhz` before comparing two rates; a contention ratio
  whose clock ratio also moved is not evidence of memory interference.
* **To remove**: root privileges to pin frequency/affinity and to validate a thermal steady state.

## 3. KV workloads are synthetic

* **What**: the KV module generates deterministic values from a seed and uses a sum-of-squares
  "score" plus seeded permutations as access patterns.
* **Consequence**: geometry can match a real model (the shipped profiles do), but value
  distributions, attention-driven access patterns, and real KV quantisation error are not modelled.
  **No result in this repository is a claim about a real model's KV-cache behaviour.**
* **Reader rule**: use KV numbers for operation cost and traffic *shape*, never as a prediction for a
  specific model.
* **To remove**: replay a recorded attention access pattern and compare generated vs real values
  before making model-level claims (roadmap 4.8).

## 4. GPU coverage is partial

* **What**: the Vulkan backend implements `strided_read`, `sequential_read`, `random_read` and the
  `empty_dispatch` calibration kernel only.
  No GPU write/copy/RMW/latency kernels, no GPU KV kernels, one command queue.
* **Consequence**: GPU numbers are read-only useful-word rates; a CPU-vs-GPU KV comparison is not
  possible, and GPU-side concurrency (several queues/occupancy) is not studied.
* **Reader rule**: a GPU row describes one dispatch shape (`items_per_invocation`, `local_size`
  recorded in the notes), not the device's capability.
* **To remove**: the write/copy/latency and KV kernels on the roadmap.

## 5. GPU timing includes submit overhead

* **Resolved in M5.1 for this device**: `VK_QUERY_TYPE_TIMESTAMP` pairs bracket the dispatch, so
  `kernel_ms` is a device measurement and `dispatch_overhead_ms = e2e_ms − kernel_ms` is reported
  next to it. `timestampPeriod` and `timestampValidBits` are recorded in `metadata.gpu`.
* **Consequence that remains**: submit cost is not constant — it is ~0.06 ms for a null kernel and
  a median ~0.38 ms for a 256 MiB dispatch on this machine. Compare `kernel_ms` when you care about
  the device and `e2e_ms` when you care about what an application would see; never mix them.
* **Devices without timestamps**: if `timestampValidBits == 0` the kernel-time metrics are omitted
  and the run says so; no number is invented.
* **Still missing (M5.2–M5.4)**: staged (`--gpu-memory staged`) transfers, GPU KV kernels, and the
  roofline/efficiency model. `transfer_ms` is therefore always 0.0 today, and there is no GPU KV
  result to compare against the CPU.

## 6. FP16 storage, not FP16 arithmetic

* **What**: FP16 is an IEEE binary16 *storage* format converted to float32 for arithmetic. Two
  decode paths exist and are recorded per run as `metadata.kv.fp16_conv`: `f16c` (8 lanes via
  `_mm256_cvtph_ps`, fused-multiply-add accumulation) and `scalar` (the reference decoder, one
  element at a time).
* **Consequence (resolved in M4.2)**: `block_scoring` used to be conversion-bound at ~5.6 GB/s on
  fp16 versus 22.2 GB/s on fp32. With the vectorised decode it reaches ~23.6 GB/s; the `scalar` mode
  still measures ~5.6 GB/s and that is the honest cost of the reference path, not a memory rate.
* **Residual**: the two modes decode bitwise-identically, but `f16c` accumulates with FMA, so scores
  differ in the last ULPs (bounded by `tests/test_kv_ops.cpp::scoring_agrees_between_decode_modes_within_rounding`).
  Do not compare absolute scores across modes; compare rates.

## 7. Definitions that a reader must not mistake for hardware facts

| Quantity | Definition | Not |
|---|---|---|
| `effective_bandwidth_gbps` | counted useful bytes / elapsed | DRAM bandwidth |
| `useful_word_bandwidth_gbps` (GPU) | `nodes × 4 B` / elapsed | all bytes the GPU fetched |
| strided/random rates | 8 B per visited element | full cache-line traffic |
| `sequential_rmw` | `elements × 16 B` (read + write) | 8 B per element |
| `combined_effective_gbps` (contention) | `cpu_concurrent + gpu_concurrent` | a hardware total; the two streams count different bytes (stated in every row) |
| `interference_ratio` | combined / sum of baselines | a causal statement |
| `quantize_dequant` useful vs total | useful = source read + f32 write; total = useful + 2n | two independent measurements |
| KV `pool_bytes` | `layers × ceil(tokens/block_tokens) × block_bytes` | live KV bytes; partial last blocks are padded |

## 8. KV block padding (*open*)

* **What**: blocks are fixed-size (`ceil(tokens / block_tokens)`), so a token count that is not a
  multiple of `block_tokens` allocates padding that `scan`/`scoring` read.
* **Consequence**: up to `(block_tokens−1)/block_tokens` extra traffic per layer relative to the
  live KV bytes — 0 for the shipped power-of-two profiles, ≤ 6 % for awkward counts.
* **Reader rule**: compare `metadata.kv.geometry.blocks × elements_per_block` with the token count;
  per-block `token_count` records the real number.

## 9. KV fold strength (*open*)

* **What**: `scan` and `metadata_traversal` use XOR folds over element bit patterns, which are
  order-independent (deliberately: results must not depend on thread count).
* **Consequence**: an implementation that visited one slot twice and skipped another could in
  principle cancel out. Mitigations: the visited-block count is compared with the reference, access
  order is verified to be a permutation, and synthetic values are unique per index.
* **To remove**: mix the element index into the fold (costs one ALU op per element).

## 10. Aggregate chase latency divides by one thread's hop count (*open*)

* **What**: the aggregate `pointer_chase` row uses the wall-clock window and thread 0's hop count.
* **Consequence**: with several threads and a non-uniform region split, the aggregate latency is off
  by at most the last thread's remainder (< 0.1 % at the default geometries). Per-thread rows are
  exact.
* **To remove**: divide by the maximum per-thread hop count, or emit no aggregate latency row.

## 11. Small repetition counts are accepted (*open*)

* **What**: `repetitions >= 2` passes validation; the documented methodology uses 10.
* **Consequence**: a standard deviation from two samples is nearly meaningless, and `cv` from very
  few samples is unstable.
* **Reader rule**: check `n` in every table; treat `n < 5` as indicative only.
* **To remove**: warn (or refuse) below 5 measured repetitions.

## 12. Concurrency: association, not causation

* **What**: CPU+GPU conditions are measured with two rendezvous points, randomised order, repeated
  sets, cooldown, thermal sampling and clock accounting.
* **Consequence**: a slowdown is *observed under co-execution*; without counters it cannot be
  attributed to DRAM, L3, driver CPU time or DVFS. The clock decomposition bounds the explanation but
  is a first-order heuristic, not a model.
* **Reader rule**: quote the clock ratio next to any slowdown; a GPU "speedup" that coincides with a
  higher iGPU clock is not a benefit of contention.

## 13. One machine, one kernel, one build

* **What**: all saved results come from the reference platform recorded in
  `docs/environment_report.md`.
* **Consequence**: nothing generalises beyond `metadata.hardware`. The analysis pipeline refuses to
  aggregate different provenance groups (CPU model, kernel, `-march`, compiler, build type,
  governor/EPP, GPU driver), so a cross-machine comparison needs its own explicit analysis.
* **To remove**: a deliberate "compare machines" view that states the configuration difference
  (roadmap 5.1).

## 14. Platform data that is unavailable unprivileged

| Item | Why unavailable | How it is recorded |
|---|---|---|
| DIMM speed / configuration | DMI tables are root-only | absent (never estimated) |
| Continuous clock/thermal trace | requires polling; only point samples are taken | `metadata.thermal`, plus ~2 ms sampling during contention windows |
| Per-core frequency | not sampled | policy-0 frequency only |
| Uncore counters | `perf_event_paranoid=2` | absent; no DRAM claim made |
| Sustained/thermal-throttled clock | needs a controlled soak | not measured |

## 15. Allocation defaults (safe, but not exhaustive)

* Default working set 256 MiB, per-run budget 2 GiB, hard refusal above 75 % of `MemAvailable`, GPU
  heap checked against the working set, KV temporaries charged to the same budget (twice when
  validation is on), allocation failure reported with the requested size.
* **Not covered**: `mmap` without `MAP_NORESERVE` means a strict-overcommit machine can fail at first
  touch rather than at allocation (reported as an error, not a crash); no cgroup accounting; no
  memory-pressure detection during a run.

## 16. Statistics are descriptive

* Medians, spreads, cv and ratios describe these runs on this machine. No significance test is
  performed and no causal claim is drawn from a ratio. Outliers are counted (IQR) and never removed;
  the raw values stay in `raw.csv` and in the analysis `variability.csv`.

## 17. UMA contention with a KV primary stream (M6)

* The aggressor is a *sustained streaming read*, not a decode loop. It competes for the
  same memory system, but a real inference engine also issues compute, which is not
  reproduced here.
* GPU-aggressor runs require a zero-copy device. When none is available the KV primary
  stream runs alone and **no** aggressor/concurrent condition is recorded — the absence is
  reported, never filled in.
* The two streams are aligned by shared gates, not by a hardware synchronisation primitive.
  `measured_skew_us` records the residual; the *start* of the measured windows is aligned,
  but a KV pass whose prepare phase is long enough arrives at the gate late (recorded as
  `warmup_wait_us`, not as interference).
* Clock decomposition is first-order: `expected = baseline_freq / concurrent_freq`,
  `unexplained = observed / expected`. For a GPU primary stream the clock is `pp_dpm_sclk`,
  which is a clock and not a throughput, so its decomposition is weaker than the CPU's and
  is labelled as such in `contention.json`.
* Only 4 or 8 CPU aggressor threads are accepted: `0` (all CPUs) starves the GPU stream
  instead of competing with it, which would measure scheduling, not memory.

## 18. The Modeled NMC engine is a model (M7)

* `m_bw`, `T_launch` and `F_nmc` are *assumptions*, not properties of any real device. The
  model's output is the break-even location as a function of those assumptions; it is not a
  prediction for a specific part.
* The compute term needs a calibrated `F_gpu_peak`, which this machine does not have (M5
  records it as uncalibrated). With `F_gpu_peak = null` the model is bandwidth-only and says
  so in every row (`Modeled NMC F_nmc basis`).
* `alpha_o` for irregular operations is anchored on the measured random/sequential read
  ratio — the closest measured analogue, not a measurement of a near-memory device.
* FLOP counts per operation are a coarse ALU count (1 per visited element, 2 for the
  scoring FMA, 4 for the quantize/dequantize chain, log2(blocks) per top-k slot). They exist
  to make the compute-vs-bandwidth crossover visible, not as a performance claim.
* Break-even is only reported where two or more measured working sets exist; the figure
  leaves the region outside the measured size range blank instead of extrapolating.
* Every model-derived number carries the `Modeled NMC` label in its column, table and
  figure title. A modelled value can therefore not be quoted as a measurement by accident.
