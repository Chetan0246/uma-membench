# Experiment methodology

How UMA-MemBench defines each CPU workload, **exactly** which bytes are counted, how
repetitions and verification are handled, and what makes a number defensible — or invalid.

The rule that governs everything else: **the tool reports what it measured.** Throughput here is
*effective* bandwidth over a defined set of useful bytes. It is never DRAM bandwidth, never a
fabricated peak, and never an inferred cache-line traffic figure (that would need PMU counters,
which are blocked on this platform — see §12).

---

## 1. What one run is

```
phase=prepare    allocate buffer(s), fill deterministic content, build permutations/chains
                 → emitted as rows: alloc_ms, init_ms, bytes_allocated
phase=warmup     `warmup` repetitions, discarded from statistics but written to raw.csv
phase=measured   `repetitions` repetitions, one aggregate row + one row per thread
phase=finalize   post-run verification (content check), emitted as verify_ms, verify_ok
```

* Allocation, initialization and verification are **timed separately** and never mixed into the
  measured rows. `summary.csv` and `metadata.summary` are computed from `phase=measured` only.
* Default protocol: **3 warm-up + 10 measured repetitions** (`--warmup`, `--repetitions`).
  Repetitions must be ≥ 2; the documented methodology uses 10.
* Every repetition is written to `raw.csv` — statistics are derived, not a replacement for raw
  data.

## 2. The workloads and their byte definitions

`elements = working_set / stride`. Every workload visits **each element exactly once per pass**
(no revisits, no misses), so the count is exact rather than estimated.

| Workload | Loop | Counted bytes per pass | Reported metric |
|---|---|---|---|
| `sequential-read` | `acc += p[i]`, stride 8 B | `elements × 8` (one 64-bit load) | `effective_bandwidth_gbps`, GB/s |
| `sequential-write` | `p[i] = v` | `elements × 8` (one 64-bit store) | same |
| `sequential-rmw` | `p[i] += k` (load + add + store) | `elements × 16` (read **and** write) | same |
| `strided-read` | `acc += p[i·s]`, configurable `s` | `elements × 8` | same |
| `strided-write` | `p[i·s] = v` | `elements × 8` | same |
| `random-read` | `acc += p[order[j]·s]`, seeded permutation | `elements × 8` | same |
| `random-write` | `p[order[j]·s] = v` | `elements × 8` | same |
| `pointer-chase` | `node = *(p + node)`, dependent loads | not counted (latency workload) | `latency_ns_per_access`, ns |
| `stream-copy` (extra) | `d[i] = s[i]` | `elements × 16` (read src + write dst) | `effective_bandwidth_gbps` |

Definitions that matter in practice:

* **`sequential-*` is defined as element stride (8 B)**, not "whatever stride you pass". If you
  pass `--stride 64` with `sequential-read` the tool refuses with a message pointing at
  `strided-read`. Otherwise two names would describe the same loop and the stride sweep would be
  an illusion.
* **`strided-*` and `random-*` share the same byte rule**, so a 64 B-strided read at the same
  elapsed time reports **1/8** the throughput of a sequential read. That is not a bug: 8 of every
  64 bytes are used, the rest are dead bytes inside fetched lines. The counted number is the
  honest "useful" rate, and `elapsed_ms` is reported alongside so the physical time is visible.
* **`random-*` visits every slot exactly once per pass.** It is not a Poisson-random access
  stream; it is a permutation, which makes the counted bytes exact and the access distribution
  uniform over the footprint (no revisits, no hot spots).
* **`pointer-chase` reports ns, not GB/s.** A dependent-load chain has memory-level parallelism of
  1; expressing it as bandwidth would be a category error.
* **RMW/copy count both directions.** Read-modify-write traffic is `elements × 16`; halve the
  reported value when comparing to a pure read.
* The same sentence is stored in every result file as
  `metadata.workload.bytes_transferred_definition`, so a result explains itself without these docs.

## 3. Effective bandwidth vs DRAM bandwidth

The tool never prints DRAM bandwidth. What it prints is:

```
effective_bandwidth_gbps = counted_bytes / elapsed / 1e9     (GB/s = 10^9 bytes/s)
```

with `counted_bytes` defined in §2. Two consequences to keep straight:

1. **At `stride > 8 B` the counted bytes are fewer than the bytes the hardware moves.** At 64 B
   stride the CPU fetches a 64 B line and reads 8 B of it. Reporting the fetched bytes would
   require knowing the line size and the per-access traffic — i.e. hardware counters, not
   timings. `elapsed_ms` is therefore always reported: divide the working set by it if you want a
   lower-bound transport rate, and label it as your own inference, not ours.
2. **Writes are not free reads.** A store to a non-resident line first fetches it (RFO). This
   shows up in the measured write numbers (write ≈ 0.7× read on this machine) and is not corrected
   for. Any "peak write bandwidth" claim that ignores RFO is wrong; we simply do not make one.

## 4. Threads, partitioning, aggregation

* The working set is split into `threads` contiguous regions, each a multiple of `stride`
  (`chunk = floor(ws / threads / stride) * stride`; the last thread takes the remainder). No
  thread touches another's region.
* Every repetition is released by a C++20 `std::barrier`, so all workers start together; the
  parent thread participates in the barrier without doing work, so its window covers exactly the
  workers' interval.
* Rows: `thread_id = -1` is the aggregate (total bytes / parent window); `thread_id ≥ 0` is that
  worker's own region and time. The per-thread rows expose imbalance.
* `--threads 0` means all CPUs allowed by `sched_getaffinity`; the resolved value is what appears
  in metadata.
* Each thread gets its own seeded permutation/chain (`seed + tid`), so regions are independent.

Measured scaling on this machine (256 MiB, 10 reps, medians):

| threads | `sequential-read` | `random-read` |
|---|---|---|
| 1 | 23.5 GB/s | 1.13 GB/s |
| 2 | 24.7 GB/s | 2.11 GB/s |
| 4 | 24.7 GB/s | 2.91 GB/s |
| 8 | 25.0 GB/s | 2.96 GB/s |

Sequential read saturates with one core (per-core DRAM limit); random read scales with outstanding
misses until the memory system saturates. Reporting both is the point — a single "bandwidth" number
would hide it.

## 5. Timing and the precision rule

* Single timing source: `std::chrono::steady_clock` (monotonic), recorded per repetition and per
  thread. No cycle counters: `rdpmc` is blocked (`perf_event_paranoid=2`) and an uncalibrated TSC
  would be a fabricated number.
* `elapsed_ms` is reported with every throughput/latency value, so a reader can judge the
  measurement window instead of trusting a bare rate.

**Precision rule (why `inner_passes` exists).** A repetition must be long enough that a ~25 ns
clock read and the barrier are irrelevant. The engine therefore makes each repetition cover at
least 8×10⁶ element visits (`inner_passes = ceil(8e6 / elements)`, recorded in metadata). This was
not a guess: with a 10⁶-element target, the *same* 32 KiB sequential-read experiment produced
medians of 38.5 and 96.7 GB/s across two runs (cv ≈ 0.4) — the repetitions (~60 µs) were being
measured by DVFS, not by memory. At the current target the same configuration gives
96.7 GB/s with cv = 0.006.

Rule of thumb when reading `elapsed_ms`:

| `elapsed_ms` | Verdict |
|---|---|
| ≥ 1 ms | timer overhead < 0.003 % |
| 0.1–1 ms | usable; quote `cv` |
| 0.01–0.1 ms | overhead-visible; treat as an upper bound |
| < 0.01 ms | invalid: increase working set or `inner_passes` |

## 6. Kernel shape (a measurement decision, not a micro-optimisation)

Read kernels use **4 independent accumulators by default** (`--accumulators 1|4`, recorded in
metadata). This is a measurement choice with a visible effect:

| working set | 1 accumulator | 4 accumulators |
|---|---|---|
| 32 KiB (L1/L2) | 64.5 GB/s | **84.0 GB/s** |
| 1 MiB (L2) | 61.8 GB/s | **71.2 GB/s** |
| 16 MiB (L3) | 66.9 GB/s | 57.1 GB/s |
| 256 MiB (DRAM) | 24.0 GB/s | 24.3 GB/s |

With a single accumulator the loop is one serial `add` chain, so it measures add throughput —
~1 load/cycle, ≈24 GB/s at this clock — *for every working set*, including L1-resident data. That
produces a flat line and hides the cache hierarchy. With 4 accumulators the loop is memory-bound
for cache-resident sizes and unchanged at DRAM (the DRAM limit is real and was not "improved").

Two implementation details that had to be right, both verified by measurement rather than assumed:

* An indexed accumulator array (`acc[a] += ...`) spills to the stack and made things **2.5×
  slower** (9.4 vs 23.5 GB/s at 32 KiB) before it was rewritten with named accumulators.
* Unit-stride loops (`p[i]`) are written separately from strided ones (`p[i·s]`) so the compiler
  can vectorise the sequential case; a runtime multiply in the index blocks it.
* The engine is compiled `-O3` regardless of `CMAKE_BUILD_TYPE`; the value is recorded in
  `software.cxx_flags`. At `-O2` GCC's very-cheap cost model declines to vectorise these loops,
  which would make the benchmark measure codegen rather than memory.

The `--accumulators 1` variant is kept deliberately: it is the control that shows how much of a
"bandwidth" number can be an artefact of loop structure.

## 7. Correctness is verified on every run

Nothing is reported before the run proves it touched the memory it claims:

| Workload | Verification | Where |
|---|---|---|
| `sequential-read`, `strided-read`, `random-read` | sum of per-thread accumulators must equal `sum_fold64(buffer) × inner_passes` — every repetition | during the run (`finalize` verdict) |
| `sequential-write`, `strided-write`, `random-write` | full scan: every element must hold the last written value | `phase=finalize` |
| `sequential-rmw` | full scan: element = `pattern + passes × kRmwIncrement` (closed form) | `phase=finalize` |
| `stream-copy` | full scan: every destination element equals its source | `phase=finalize` |
| `pointer-chase` | each thread's chain is a single Hamiltonian cycle over its region | `phase=finalize` |

A failure throws with the offending slot, the expected and the found value, and exits with code 5
(`verification`). The result directory is left without `metadata.json`, so it cannot be mistaken
for a measurement. Because the read check is additive (not XOR), an even number of identical
passes cannot cancel out.

## 8. Memory budget (safe by default on a 16 GB machine)

* Default working set: **256 MiB**. Default per-run budget: **2 GiB** (`--max-size`).
* A run must satisfy **both** limits, or it refuses:
  * `required ≤ --max-size` (policy: never auto-allocate "all RAM");
  * `required ≤ 75 % of MemAvailable` (safety, measured at run time).
* `required` = data + destination (copy) + permutation index (random: 4 B per element) + 64 KiB.
* Both the requirement and the limit are stored in metadata
  (`memory_required_bytes`, `memory_budget_bytes`, `memory_available_bytes`).
* Allocation failure is reported with the size and a hint, never as a crash.

## 9. Working-set sweeps

```sh
uma-bench cpu --workload sequential-read --sweep 32KiB,1MiB,16MiB,256MiB --threads 1
uma-bench cpu --workload pointer-chase   --sweep-preset caches --threads 1
```

* Each size is a **separate experiment** with its own directory, metadata and raw rows — so a
  sweep is a set of independently valid measurements.
* `--sweep-preset caches` derives sizes from the *discovered* cache hierarchy
  (L1d/2, L1d, L2, L3, 2×L3, 4×L3, plus one DRAM-sized point), rounded to a multiple of the
  stride and clipped to the budget. No cache size is hard-coded.
* Explicit `--sweep` lists that exceed the budget are an **error**; preset sizes that exceed it are
  skipped with a message (they were derived, not chosen).
* `sweep-summary.csv` in the output root has one row per experiment (median/mean/stdev/min/max/n).

## 10. Noise sources on the reference machine

| Source | Evidence | Handling |
|---|---|---|
| amd-pstate EPP, `powersave`, boost | `/sys/.../cpufreq/*` | recorded per run, not changed (needs root) |
| No affinity pinning | no `taskset`/`numactl`/`hwloc` | variance is reported (`cv`, per-thread rows, min/max) |
| SMT 8C/16T | `topology/thread_siblings` | recorded; >8 threads contend for L1/L2 |
| THP `madvise` | sysfs | advise attempted, outcome recorded |
| `pcie_aspm=force … powersupersave` | `/proc/cmdline` | recorded verbatim |
| iGPU sharing the same pool | sysfs VRAM/GTT | recorded; a desktop session is a real co-tenant |
| Short repetitions | §5 | `inner_passes` target + `cv` |

Because frequency and affinity are not pinned, **`cv` is part of the result**: quote it.

## 11. Reference observations (one machine, one session)

Ryzen 7 250, 8C/16T, DDR5 UMA, Fedora 44 / kernel 7.3.3, GCC 16.2.1, `-O3 -march=x86-64-v3`,
governor `powersave`, EPP `balance_performance`. 3 warm-up + 10 measured repetitions. These are
reproducible observations from this tool on this machine; they are **not** claims about any
product, and the saved copies live in `samples/cpu-sweep/`.

Working-set sweep, 1 thread (see `samples/cpu-sweep/sweep-summary.csv`):

| Working set | `sequential-read` median (cv) | `pointer-chase` median (cv) |
|---|---|---|
| 32 KiB | 95.1 GB/s (0.20) | 1.27 ns (0.25) |
| 1 MiB | 75.2 GB/s (0.03) | 10.45 ns (0.03) |
| 16 MiB | 53.7 GB/s (0.17) | 48.96 ns (0.15) |
| 256 MiB | 24.3 GB/s (0.04) | 104.29 ns (0.009) |

That is the cache hierarchy appearing from measurement alone: L1/L2-resident streaming ≫ L3 ≫ DRAM,
and latency stepping 1.3 → 10.5 → 49 → 104 ns. No cache size is hard-coded anywhere.

Across three sessions these medians moved by ~10-20 % at the cache-resident points (32 KiB read:
95.1, 95.4, 95.9, 84.0 GB/s) and by ~3 % at 256 MiB — consistent with unpinned DVFS, not with a
change in the workload. Quote `cv` and the second decimal only where `cv` supports it.

All eight workloads, 64 MiB, 1 thread, medians (n = 10):

| Workload | median | stdev | counted bytes/pass |
|---|---|---|---|
| `sequential-read` | 24.21 GB/s | 0.59 | 64 MiB |
| `sequential-write` | 17.24 GB/s | 1.33 | 64 MiB |
| `sequential-rmw` | 30.18 GB/s | 1.31 | 128 MiB |
| `strided-read` (64 B) | 3.02 GB/s | 0.09 | 8 MiB |
| `strided-write` (64 B) | 2.18 GB/s | 0.10 | 8 MiB |
| `random-read` | 1.29 GB/s | 0.03 | 8 MiB |
| `random-write` | 1.10 GB/s | 0.06 | 8 MiB |
| `pointer-chase` | 96.0 ns/access | 4.02 | not counted |

Note what the strided rows mean: with 64 B stride the counted bytes are 1/8 of the working set, so
3.02 GB/s useful corresponds to the same wall time as the 24 GB/s sequential case (the hardware
moves the same lines either way; only 1/8 is used). This is exactly the distinction §3 insists on.

## 12. What this tool does *not* measure

* **DRAM traffic and utilization** — needs `amd_umc`/`amd_df` PMU counters; `perf_event_paranoid=2`
  and `dmesg_restrict=1` block them without privileges. Not inferred, not guessed.
* **Cycle counts** — `rdpmc` blocked; `rdtsc` needs per-machine calibration (roadmap).
* **Stall attribution** (RFO vs TLB vs bank conflicts) — needs counters.
* **NUMA effects** — single NUMA node on this platform.
* **GPU numbers in this doc** — the Vulkan backend implements `strided-read` only and reports
  *useful-word* bandwidth; see `docs/result_schema.md` and the roadmap.

## 13. Rules for reporting, and a checklist

1. Quote the configuration with the number: workload, working set, stride, threads, warm-up,
   repetitions, `-march`, `--accumulators` (it is in metadata).
2. Prefer median + `cv` + min/max (or the bootstrap CI from the Python layer) over a bare mean.
3. Compare only experiments that differ in the variable of interest.
4. Never compare a strided/random "effective" number with a sequential one without accounting for
   the counted-bytes ratio (§2).
5. If `cv > 0.2` or `elapsed_ms < 0.1`, say so in the same sentence as the number.
6. Absent fields (e.g. DIMM speed, root-only) are "not recorded", never estimated.

Before publishing a number:

- [ ] `metadata.json` exists and says `"status": "complete"`.
- [ ] `finalize` row has `verify_ok = 1` (the run proved it touched its memory).
- [ ] `warmup ≥ 1` and no monotonic warming trend across measured rows.
- [ ] `elapsed_ms ≥ 0.1` for every quoted repetition.
- [ ] `cv` quoted; if > 0.1, soften or lengthen the repetition.
- [ ] `software.march` and `software.cxx_flags` are what you intended.
- [ ] `python -m uma_membench verify <dir>` reports the summary consistent with `raw.csv`.

## 14. Threats to validity

* **Construct**: "bandwidth" is only as meaningful as its byte definition (§2).
* **Internal**: unpinned frequency/affinity on a machine also driving a desktop and an iGPU.
* **External**: one machine, one kernel version, one memory configuration; no claim generalises
  beyond `metadata.hardware`.
* **Conclusion**: 10 repetitions support a median and a bootstrap CI, not fine-grained significance
  testing on heavy-tailed data.
