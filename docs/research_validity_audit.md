# Research validity audit — UMA-MemBench

Independent review of the whole repository against sixteen failure modes that make a memory
benchmark untrustworthy. Every finding was verified in the code before being fixed: nothing here is
based on the fact that the project compiles or that earlier runs produced plausible numbers.

**Verdict: the critical and high-severity findings below are resolved, with regression tests.
The project is *not* yet research-grade for claims that need hardware counters, cross-machine
comparison, or real-model KV behaviour — see §18 and `docs/known_limitations.md`.**

Audit date: 2026-12-05 · Scope: `src/`, `include/`, `python/`, `analysis/`, `docs/`, `scripts/` ·
Method: read every measurement path, then re-derive its byte/时间 accounting by hand, then build a
targeted test for each suspicion.

| Severity | Found | Resolved | Open |
|---|---|---|---|
| Critical | 1 | 1 | 0 |
| High | 3 | 3 | 0 |
| Medium | 8 | 5 | 3 |
| Low | 7 | 3 | 4 |

---

## 1. Incorrect memory bandwidth calculations

**Finding 1.1 — High — resolved.** GPU runs recorded the *CPU* byte-counting rule.

* Location: `src/runner.cpp:226` (before the fix), `outcome.bytes_per_pass =
  counted_bytes_per_pass(...)`; now `src/runner.cpp:264`.
* Problem: `counted_bytes_per_pass()` implements the CPU rule (`elements × 8 B`). The Vulkan kernel
  reads one 32-bit word per node (`nodes × 4 B`) and its rows emit `useful_bytes = nodes*4`. One
  artefact therefore contained two contradictory byte counts.
* Distortion: a reader dividing `metadata.workload.bytes_transferred_per_pass` by elapsed time gets
  exactly 2× the GPU rate the rows report, and any downstream tool that trusts either number
  silently disagrees with the other.
* Correction: the rule is now backend-aware; the GPU path records `nodes × 4`. Regression test:
  `tests/test_metadata_consistency.cpp::gpu_run_records_gpu_counting_rule_consistently` asserts both
  the metadata value and the row metric, and asserts the CPU value is *absent*.

**Finding 1.2 — Medium — documented, by design.** Strided/random CPU workloads count `elements × 8`
while the hardware fetches whole cache lines.

* Location: `src/types.cpp` (`counted_bytes_per_pass`), `docs/experiment_methodology.md` §2–3.
* This is a definition, not an error: 8 of every 64 bytes at `stride=64 B` are useful, so the rate
  is ~1/8 of a sequential rate at the same wall time. It is labelled `effective_bandwidth_gbps`
  everywhere and `elapsed_ms` is always reported so the physical time is visible.
* Remaining risk: a reader who ignores the label will over-interpret. Mitigation: the definition
  string travels inside every result file.

**Finding 1.3 — Medium — resolved (analysis).** The combined CPU+GPU "effective rate" adds two
different byte conventions.

* Location: `analysis/umb_analysis/summary.py:338` (`counted_bytes_note`).
* Correction: every interference row now carries an explicit note ("CPU counts 8 B/element, GPU
  counts 4 B/node; not a DRAM or hardware total"), so the CSV cannot be read as a hardware limit.
  Regression test: `analysis/tests/test_analysis.py::test_interference_table_states_the_counted_byte_convention`.

**Finding 1.4 — Low.** `pointer_chase` reports no throughput (correct) but its `elements` field still
reports the chain length, which a naive consumer could multiply by 8 B. The transfer definition for
that workload says explicitly that no throughput is reported.

## 2. Incorrect latency measurements

**Finding 2.1 — Low — open (documented).** The aggregate chase latency uses thread 0's hop count.

* Location: `src/backends/cpu_backend.cpp:384` (`latency_metrics(t.window_seconds, hops.front())`).
* Problem: with `threads > 1` the last thread may own a slightly larger region, so `hops` differ per
  thread. The aggregate row divides the wall-clock window by thread 0's hop count.
* Distortion: ≤ one block of elements — for the default geometries the per-thread node counts differ
  by at most `stride` worth of slots (last-thread remainder), i.e. < 0.1 % at 64 MiB, but it is not
  zero and it is not stated in the row.
* Correction (not applied): divide by the *maximum* per-thread hop count, or emit only per-thread
  latency rows for the aggregate. Tracked in `docs/known_limitations.md`.

**Finding 2.2 — Low — documented.** The chase measures dependent-load latency through a
software-built chain; the chain stores byte offsets inside the buffer, so each hop is one load plus
one `memcpy` of 8 bytes (compiled to a load). No prefetch distance is modelled.

## 3. Compiler optimisations eliminating benchmark work

**Finding 3.1 — Medium — resolved.** The optimisation sink was a `volatile` global written with a
non-atomic read-modify-write from every worker.

* Location: `src/backends/cpu_backend.cpp:42-44` (before), now `src/parallel_reps.h:37`.
* Problem: `volatile` does not make `g_sink = g_sink + v` atomic; concurrent writers race (undefined
  behaviour) and updates are lost. It also gave a false sense of "nothing can be optimised away".
* Distortion: the sink only exists to keep loads alive; a racing sink is UB, and UB in the measured
  loop is exactly what a benchmark must not contain.
* Correction: `std::atomic<std::uint64_t>` with relaxed `fetch_add`. The real guarantee that work is
  not eliminated comes from the verifications (read folds, memcmp'd outputs, score arrays), which
  are compared against a reference on every run.

**Finding 3.2 — checked, no defect.** Read kernels accumulate into an observable value that is
verified against a reference sum; write/gather/quantize kernels write to buffers that are later
`memcmp`'d or rescanned. No measurement depends on the sink alone.

## 4. Missing synchronisation in GPU measurements

**Finding 4.1 — Critical — resolved.** Host-mapped memory was used without flush/invalidate on
non-coherent memory types.

* Location: `src/backends/vulkan_backend.cpp:459-467, 487-491, 627, 693` (before); fix at
  `:420-441` (coherence detection + helpers), `:488`, `:513`, `:653`.
* Problem: the backend selects a `DEVICE_LOCAL|HOST_VISIBLE` type but never checked
  `HOST_COHERENT`. For a non-coherent type the host must `vkFlushMappedMemoryRanges()` after writing
  (which is how the KV pool and the permutation index are filled) and
  `vkInvalidateMappedMemoryRanges()` before reading (which is how the fold verification result is
  read). This machine's RADV GTT type happens to be coherent, so the bug was invisible here.
* Distortion: on a non-coherent implementation the GPU can read stale pool data (garbage
  measurements that still "complete") or the host can read a stale sink (verification passing or
  failing for the wrong reason). Either way the verification guarantee evaporates — the exact
  failure mode a benchmark must not have.
* Correction: coherence is detected and recorded in the run notes; explicit flush/invalidate are
  issued when required. The metric is unchanged on coherent hardware (verified: `HOST_COHERENT=yes`
  on this machine, and the fold verification still passes).

**Finding 4.2 — checked, no defect.** Timing brackets `vkQueueSubmit`…`vkWaitForFences`, so the
measured window includes actual GPU completion. The inaccuracy that remains (submit overhead,
no timestamp queries) is documented rather than subtracted by a guess.

## 5. Allocation/initialisation time inside execution time

**Finding 5.1 — checked, no defect (CPU/KV).** `alloc_ms`, `init_ms`, `selection_prep_ms` and
`reference_ms` are emitted as `phase=prepare` rows; `verify_ms` as `phase=finalize`; statistics use
`phase=measured` only (`src/backends/cpu_backend.cpp`, `src/kv/kv_experiment.cpp`,
`analysis/umb_analysis/summary.py`).

**Finding 5.2 — Medium — documented.** The GPU's per-run setup is ~1 s (instance, pipeline, 64 MiB
zero-copy fill, verification dispatch). For *single-stream* GPU runs it is correctly outside the
timed loop, but for **concurrent** runs the CPU stream must wait for it — which is why the
concurrency driver added a second gate before warm-up (`docs/contention_methodology.md` §3). The
residual wait is recorded as `synchronisation.warmup_wait_us`.

## 6. Incorrect cache / working-set assumptions

**Finding 6.1 — checked, no defect.** No cache size is hard-coded anywhere: sizes come from sysfs
(`src/hardware.cpp`) and the sweep presets derive from the discovered hierarchy. The documented
reference curve (95 → 75 → 54 → 24 GB/s) is consistent with the recorded 32 KiB / 1 MiB / 16 MiB
caches.

**Finding 6.2 — Medium — documented.** Blocks are fixed-size, so a geometry whose token count is not
a multiple of `block_tokens` allocates padding that is counted in `pool_bytes` and read by
`scan`/`scoring`.

* Location: `src/kv/kv_experiment.cpp` (metadata `token_count` reports the real count),
  `src/kv/kv_model.cpp` (`blocks_per_layer()` uses `ceil`).
* Distortion: up to `(block_tokens-1)/block_tokens` per layer of extra traffic — 0 for the
  power-of-two profiles shipped here, ≤ 6 % for awkward token counts.
* Correction: documented (see `docs/known_limitations.md`); the per-block `token_count` makes the
  padding detectable from the artefacts.

## 7. Thread synchronisation bugs

**Finding 7.1 — High — resolved.** A worker exception deadlocked the whole experiment.

* Location: `src/backends/cpu_backend.cpp` `run_parallel` (catch outside the repetition loop) and the
  same structure in `src/kv/kv_experiment.cpp`; now `src/parallel_reps.h:70-100`.
* Problem: a worker that threw inside the timed body left the loop without reaching the closing
  `std::barrier::arrive_and_wait()`. Every other worker and the parent thread blocked forever.
* Distortion: an experiment that should fail loudly instead hangs (CI timeout), and in the
  contention driver a hung worker would keep the GPU stream spinning too. Worse, a *partially*
  completed run would look like a slow one if it were ever killed and inspected.
* Correction: the catch moved inside the loop; a failed worker still arrives at both barriers, does
  no work, and the failure is rethrown after the join. One shared harness now serves both the CPU
  backend and the KV module, so the fix cannot drift. Regression tests:
  `tests/test_parallel_reps.cpp` (throwing worker on rep 1 and on rep 0 both fail within 5 s instead
  of hanging; normal runs still count every repetition).

**Finding 7.2 — checked, no defect.** Barrier participant counts match on both sides (workers + the
parent thread, two arrivals per repetition); the concurrency gate is invoked by the parent before its
first arrival, so workers are parked when the gate blocks (`src/backends/cpu_backend.cpp`).

## 8. Data races and undefined behaviour

**Finding 8.1 — Medium — resolved.** `volatile` sink (see Finding 3.1).

**Finding 8.2 — checked, no defect.** Per-worker result slots are distinct vector elements; the
contention streams write to separate row vectors and are merged after `join()`; `ClockSampler`
guards its samples with a mutex; `StartGate` uses mutex + condition variable; the measured-sampling
flag is mutex-guarded.

**Finding 8.3 — checked, no defect (with a caveat).** `memory_order_relaxed` atomics are used only
for counters/flags whose ordering is established by `join()` or a barrier.

## 9. Incorrect random access patterns

**Finding 9.1 — checked, no defect.** `build_permutation()` is a seeded Fisher–Yates permutation, so
each slot is visited exactly once per pass — asserted by
`tests/test_workload.cpp::permutation_is_complete_and_seeded` and the `is_permutation` checks. The
KV `random_read` GPU kernel uses the same permutation through an index buffer and its fold is
verified against the host reference.

**Finding 9.2 — Low — documented.** The KV *strided* block order visits multiples of the stride
first and then the remaining blocks in index order, so it is not a pure stride pattern at the tail.
Location: `src/kv/kv_model.cpp` (`build_block_order`). Distortion: the last `gcd`-dependent fraction
of a pass is sequential. Correction (not applied): document per-branch, or interleave the remainder.
That behaviour is now stated in `docs/known_limitations.md`.

## 10. Incorrect KV workload byte accounting

**Finding 10.1 — Medium — resolved (earlier milestone, re-verified here).** Quantization reported a
double-averaged mean error (`14.5` for values in `[-1, 1]`).

* Location: `src/kv/kv_ops.cpp` (slice merge), now accumulating raw sums
  (`SliceResult::quant_error_sum`, divided once in the driver).
* Correction verified: mean error is now 0.0020 against a 0.0079 block scale, i.e. inside the
  ≤ scale/2 rounding bound; asserted by `tests/test_kv_ops.cpp::quantization_reports_bounded_error`.

**Finding 10.2 — checked, no defect.** Per-operation accounting matches
`docs/kv_workload_model.md` §4 exactly for all seven operations, including the `useful = total`
equality for every op except `quant_dequant` (asserted by
`tests/test_kv_model.cpp::traffic_accounting_matches_the_documented_rules`).

**Finding 10.3 — Low — open.** `scan`/`metadata` folds are XOR-based, so an implementation that read
one block twice and skipped another could in principle cancel out. Mitigations already in place: the
visited-block count is compared to the reference, the access order is verified to be a permutation,
and synthetic element values are unique per index. A stronger fold (e.g. mixing the element index)
would remove the residual risk; tracked in `docs/known_limitations.md`.

## 11. Invalid comparisons between CPU and GPU results

**Finding 11.1 — Medium — resolved (analysis).** The backend-comparison figure fell back to "best
number per backend" across *different* workloads and working sets.

* Location: `analysis/umb_analysis/figures.py` (`max(v)` per backend) and
  `analysis/umb_analysis/summary.py` (`backend_comparison`).
* Distortion: a 32 KiB CPU run compared with a 256 MiB GPU run reads as a backend comparison when it
  is a size comparison.
* Correction: the fallback now requires the **same workload and working set on ≥ 2 backends**;
  otherwise the analysis is reported as insufficient data with that reason. Regression test:
  `test_backend_comparison_refuses_unmatched_configurations`.

**Finding 11.2 — Medium — documented.** Even a matched CPU/GPU pair counts different bytes (8 B per
element vs 4 B per node) and measures different things (host threads vs a command queue). Both are
labelled; the docs state that a CPU-vs-GPU KV comparison is not yet possible because there is no GPU
KV kernel.

## 12. Missing hardware metadata

**Finding 12.1 — Medium — resolved.** Plain (non-contention) runs recorded no clock or thermal state.

* Location: `src/runner.cpp:301` (new), `src/serialize.cpp` (`metadata.thermal`).
* Problem: governor/EPP were recorded, but not the *actual* frequency during the run, so a reader
  could not tell whether two bandwidth numbers were taken at the same clock — the largest
  confounder on an unpinned machine.
* Correction: every run now samples thermal/clock/energy before and after the measured loop and
  writes `metadata.thermal.{before,after,run_energy_joules}`. Regression test:
  `tests/test_metadata_consistency.cpp::cpu_run_records_bytes_and_thermal_state`.
* Still missing (documented): DIMM speed/configuration (DMI is root-only here, recorded as empty
  rather than guessed), per-core frequencies, continuous clock traces (only point samples).

## 13. Inadequate repetitions or statistical analysis

**Finding 13.1 — Low — open.** `repetitions >= 2` is accepted, which yields a stdev from two samples.

* Location: `src/config.cpp:280`.
* Distortion: a "±" derived from n=2 is nearly meaningless; the documented methodology uses 10.
* Correction (not applied): warn at plan time when `repetitions < 5`, or require ≥ 5 for published
  configurations. Tracked in `docs/known_limitations.md`.

**Finding 13.2 — checked, no defect.** Statistics are sample stdev (n−1), linear-interpolated
percentiles, cv, and an IQR outlier *count*; every raw repetition is kept in `raw.csv` and in the
analysis `variability.csv`; the Python layer refuses to drop outliers silently.

## 14. Incorrect units or misleading plots

**Finding 14.1 — Medium — resolved (analysis).** Plot series were grouped by workload/backend/threads
only.

* Location: `analysis/umb_analysis/figures.py` (`_series` call sites).
* Distortion: a stride sweep at one working set was drawn as a vertical line inside the working-set
  figure — two configurations conflated in one curve.
* Correction: series are grouped by every *other* configuration field, so exactly one field varies
  per line; axis labels carry explicit units (`GB/s = 10^9 B/s`, ns, µs, MiB, bytes, threads).

**Finding 14.2 — Low — open.** `10_analysis_coverage` renders a categorical matrix with a 0–1 x-axis
and no ticks; the x-axis label states the experiment count rather than a quantity.

## 15. Unreproducible experiment configurations

**Finding 15.1 — Low — resolved (analysis).** Reconstructed reproduction commands omitted the
settings that define a run: `--selected-blocks`, `--sets`, `--no-randomize-order`, `--max-size`,
`--accumulators`, `--no-validate`, and `--force`.

* Location: `analysis/umb_analysis/report.py` (`_repro_command`).
* Correction: all of those are emitted when they differ from the defaults; empty parts are filtered.
  Regression test: `test_reproduction_commands_include_the_defining_settings`.

**Finding 15.2 — Low — resolved (this audit).** The contention metadata did not record `sets`, so a
"repeat the condition set twice" run could not be reproduced from its own metadata. `ContentionInfo`
now carries `sets` and serialises it.

**Finding 15.3 — checked, no defect.** `-march` is explicit (`native` is refused), seeds and
protocol are recorded, experiment ids hash the configuration, and the analysis groups by provenance
so two build flags never merge.

## 16. Unsafe memory allocation defaults

**Finding 16.1 — checked, no defect.** Defaults are conservative: 256 MiB working set, 2 GiB
per-run budget, plus a hard refusal above 75 % of `MemAvailable`; the GPU path additionally refuses a
working set larger than the host-visible heap; the KV path charges its temporaries (twice when
validation is enabled) against the same budget; allocation failure is an error with the requested
size, never a crash.

**Finding 16.2 — Low.** `mmap` is used without `MAP_NORESERVE`, so on a machine with strict
overcommit the allocation can fail late (at first touch). The failure is caught and reported as an
`Error`, so this is a message-quality issue rather than a safety one.

---

## 17. What was changed by this audit (and how it is verified)

| # | Change | File | Test |
|---|---|---|---|
| 1 | Vulkan flush/invalidate for non-coherent mapped memory + coherence recorded | `src/backends/vulkan_backend.cpp` | run log shows `HOST_COHERENT=…`; fold verification still passes |
| 2 | Worker exceptions can no longer deadlock the barriers (one shared harness) | `src/parallel_reps.h`, `src/backends/cpu_backend.cpp`, `src/kv/kv_experiment.cpp` | `tests/test_parallel_reps.cpp` (2 throwing-worker cases) |
| 3 | GPU byte counting is backend-aware | `src/runner.cpp` | `tests/test_metadata_consistency.cpp` |
| 4 | Sink is atomic (no UB data race) | `src/parallel_reps.h` | `tests/test_parallel_reps.cpp::sink_is_atomic_…` |
| 5 | Thermal/clock/energy recorded for every run | `src/runner.cpp`, `src/serialize.cpp` | `tests/test_metadata_consistency.cpp` |
| 6 | Backend comparison requires matched configurations | `analysis/umb_analysis/summary.py` | `test_backend_comparison_refuses_unmatched_configurations` |
| 7 | Interference rows state the counted-byte conventions | `analysis/umb_analysis/summary.py` | `test_interference_table_states_the_counted_byte_convention` |
| 8 | Reproduction commands complete + `sets` recorded | `analysis/umb_analysis/report.py`, `src/contention.cpp`, `src/serialize.cpp` | `test_reproduction_commands_include_the_defining_settings` |

Test counts after the audit: **101 C++ cases** (was 94), **24 Python analysis cases** (was 20),
plus the CTest end-to-end analysis run. No raw experimental data was modified: the saved samples in
`samples/` are untouched, and the metadata changes above apply to *future* runs (older directories
simply lack the new `thermal` block, which the analysis treats as "not recorded").

## 17b. Addendum — findings from implementing M4 (SPEC_M4_M5.md)

Two further defects were found while implementing the M4 milestones, both in code that the first
audit pass had accepted:

**Finding A (High) — resolved.** `uma-bench kv` silently ignored flags whose value equalled the
default whenever `--profile` was used.

* Location: `src/cli.cpp` (`parse_kv_cli`): the profile was loaded *after* the flag loop, and the
  code then tried to re-apply "anything that differs from the default" by comparing against the
  default values.
* Distortion: `--fp16-conv scalar` (default is `auto`) and `--threads 0` were discarded, so a run
  recorded `fp16_conv: f16c` while the operator believed they had asked for the reference path.
  Reproducibility and configuration honesty both broken.
* Correction: the profile is loaded in a pre-scan *before* the flags, and every flag is applied
  directly — no default comparison anywhere. Regression test:
  `tests/test_cli.cpp::kv_fp16_conv_and_sweep_flags`.

**Finding B (High) — resolved.** Two runs that differed only in a configuration field shared one
experiment id, so one silently replaced the other (`--force`) or collided.

* Location: `src/runner.cpp` (`make_experiment_id`) and `src/kv/kv_experiment.cpp`.
* Distortion: `--pin physical` vs `none`, `--accumulators 1` vs `4`, and `--fp16-conv scalar` vs
  `f16c` all produced the same directory name; the results of the first run were lost, and the
  remaining directory's metadata disagreed with the command that "produced" it.
* Correction: the id now includes the pin policy (and the KV id the FP16 decode mode and the
  selectivity), and the hash covers accumulators. Regression coverage: pinning/`fp16_conv` are
  asserted in `tests/test_metadata_consistency.cpp` and the sweep tests.

## 18. Remaining risks (not resolved here, by design)

1. **No hardware counters.** No DRAM traffic, bank-conflict or stall attribution is possible in an
   unprivileged process on this platform. Every number is an *effective* rate over a documented byte
   count. This is the single largest limitation for any claim about memory-system behaviour.
2. **Unpinned clocks/affinity.** Frequency is now *recorded* per run (Finding 12.1) but not pinned;
   comparisons across sessions still carry clock variation, quantified by `cv` and, for contention
   runs, by the clock accounting.
3. **KV workloads are synthetic.** Shapes can match a real model; value distributions, attention
   patterns and quantisation error cannot be assumed to. No claim about real KV-cache behaviour is
   made anywhere.
4. **Single machine, single kernel.** Nothing here generalises beyond the recorded
   `metadata.hardware`.
5. **Known low-severity items** listed as open above (aggregate chase hop count, KV padding,
   XOR-fold strength, `repetitions >= 2`, strided block-order tail, coverage-plot axis).

**Conclusion.** With the critical and high findings fixed and tested, the *instrument* is now
internally consistent: it cannot silently mislabel GPU bytes, cannot hang on a worker failure, cannot
verify a GPU fold through unsynchronised host reads, and records the clock state for every run.
That is a prerequisite for research-grade work, not a substitute for it — claims that need hardware
counters, multiple machines, or real-model KV traces remain out of scope until the items in
`docs/known_limitations.md` are addressed.
