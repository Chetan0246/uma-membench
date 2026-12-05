# UMA-MemBench Specification: Milestones M4 & M5 (UMA-KVScope Foundation)

## 0. Global Invariants (Non-Negotiable)
Read existing files before editing. Match the codebase's existing C++20 style, namespaces, error codes, and CMake/Ninja conventions.

1. **Zero silent regressions:** All existing `ctest` cases and Python tests (`pytest` / `analysis/tests/run_pipeline_check.py`) MUST pass at every milestone gate.
2. **Never fabricate or weaken verification:**
   - Every new CPU and Vulkan KV kernel MUST validate output against the existing single-threaded CPU reference in `src/kv/` and exit with code **5** on mismatch (leaving no `metadata.json`).
   - Every timed loop MUST preserve an un-eliminated checksum/output sink outside the timed window.
   - Never drop outliers, never interpolate missing CSV rows, never overwrite checked-in `samples/`.
3. **Reproducible flags only:** Keep `UMB_MARCH=x86-64-v3` (never `-march=native`). Keep `-O3` on benchmark kernels.
4. **Backward-compatible schema:** Extend `raw.csv`, `summary.csv`, and `metadata.json` additively (bump schema version `1.1` -> `1.2` only when adding columns/fields) so existing `analysis/analyze.py` still parses older `samples/` runs cleanly.
5. **Respect prior audit fixes:** On non-coherent host-mapped Vulkan memory, always call `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`. Never introduce shared `volatile` writes across threads or uncaught worker exceptions across barriers.

---

## Milestone M4: CPU KV Hardening, Pinning & Break-Even Sweeps

### M4.1 — Repo & Hardware-Doc Corrections
- Correct the microarchitecture misstatement in `README.md` and `docs/environment_report.md`: the **AMD Ryzen 7 250 (Hawk Point)** is **Zen 4** (8C/16T, 16 MiB L3, 12-CU Radeon 780M), not Zen 5, so GCC mapping it to `znver4` is accurate.
- Add an `MIT` `LICENSE` file at repo root (owner: `Moorthy Chetan`, year: `2026`) and remove the "No licence file yet" bullet from `README.md` and `docs/known_limitations.md`.

### M4.2 — F16C Conversion Audit & Vectorization (`src/kv/kv_math.cpp`, `src/kv/kv_ops.cpp`)
- **Audit first:** Inspect `src/kv/kv_math.cpp` and `src/kv/kv_ops.cpp` (and disassemble `build/uma-bench` around `scoring` and `quant` with `objdump -d`) to confirm why FP16 `scoring` ran at ~5.7 GB/s vs ~22.2 GB/s for FP32.
- **Keep the reference scalar:** Never alter the single-threaded scalar reference decoder used for verification.
- **Add hardware F16C path:** Guarded by `#if defined(__F16C__) && defined(__AVX2__)` (enabled under `-march=x86-64-v3`), implement vectorized FP16->FP32 conversion (`_mm256_cvtph_ps`) and fused dot-product/accumulation (`_mm256_fmadd_ps`) for `scoring` and `quant` (plus `scan` if it decodes FP16).
- **Expose CLI toggle:** Add `--fp16-conv <auto|f16c|scalar>` to `uma-bench kv` (default `auto` -> `f16c` when compiled with `__F16C__`, else `scalar`). Record `kv.fp16_conv` in `metadata.json`.
- **Tests (`tests/test_kv_ops.cpp`):**
  - Assert `f16c` and `scalar` produce bit-for-bit identical FP32 results across all normal, subnormal, zero, and negative finite binary16 inputs (excluding NaNs).
  - Assert all 7 KV ops pass reference verification under both `--fp16-conv scalar` and `--fp16-conv f16c`.

### M4.3 — CPU Thread Pinning (`include/umembench/config.h`, `src/backends/cpu_backend.cpp`, `src/kv/kv_ops.cpp`)
- Add `--pin <none|physical|compact>` to `cpu`, `kv`, and `contention` subcommands (default `none` to preserve backward compatibility).
  - `none`: current OS-scheduled behavior.
  - `physical`: parse `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` (fallback to Linux `sysconf` order if unavailable) and pin worker `i` to distinct physical cores first (one thread per core up to physical core count, then SMT siblings) via `pthread_setaffinity_np`.
  - `compact`: pin worker `i` to logical CPU `i`.
- Apply pinning inside each worker thread *before* the warmup barrier so allocation/touch and measured passes stay on the assigned core.
- Record `cpu_pin_policy` and `pinned_cpus` (ordered integer list) in `metadata.json`.
- **Tests (`tests/test_cpu_workloads.cpp`, `tests/test_cli.cpp`):** Verify CLI parsing, metadata serialization, and that `sched_getcpu()` inside pinned workers matches the requested affinity set.

### M4.4 — KV Size & Selectivity Sweeps (`src/kv/kv_experiment.cpp`, `src/cli.cpp`, `experiments/kv_profiles/`, `scripts/`)
- Extend `uma-bench kv` with sweep flags mirroring `cpu --sweep`:
  - `--sweep-tokens <list>` (e.g. `256,1024,4096,16384,32768,65536`)
  - `--sweep-selectivity <list>` (fractions in `(0, 1]`, e.g. `0.01,0.05,0.10,0.25,0.50`, converting `k = max(1, round(selectivity * num_blocks))` for `topk`, `gather`, `compact`; reject or warn cleanly if applied to non-selective ops).
  - `--selectivity <float>` for single runs (mutually exclusive with explicit `--top-k` if both conflict).
- Emit `<out>/kv-sweep-summary.csv` with one row per run including `op`, `backend`, `tokens`, `pool_bytes`, `selectivity`, `k_blocks`, `threads`, `pin`, `fp16_conv`, `median_ms`, `iqr_ms`, `cv`, `useful_gbps`, `total_gbps`.
- Add `scripts/kv_cpu_sweep.sh` running all 7 KV ops across tokens `{256,1024,4096,16384,32768,65536}` and selectivities `{0.01,0.05,0.10,0.25,0.50}` with `--pin physical` (skipping runs that exceed `--max-size`).

### M4 Verification Gate (Must All Pass Before Starting M5)
```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C build
ctest --test-dir build --output-on-failure
objdump -d build/uma-bench | grep -E "vcvtph2ps|vfmadd" | head -n 20
./build/uma-bench kv --profile experiments/kv_profiles/llama3_8b_4k.json --op scoring --fp16-conv scalar --pin physical --threads 8 --out results/m4_check_scalar
./build/uma-bench kv --profile experiments/kv_profiles/llama3_8b_4k.json --op scoring --fp16-conv f16c --pin physical --threads 8 --out results/m4_check_f16c
python3 analysis/tests/run_pipeline_check.py