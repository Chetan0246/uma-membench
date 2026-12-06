You are completing `uma-membench` into a submission-ready empirical artifact (`v1.0-cal`) for the 4-page IEEE Computer Architecture Letters paper **UMA-KVScope: Operation-Level Break-Even Characterization of KV-Cache Processing**.

Read existing files before editing. Follow all existing C++20 style, CMake/Ninja rules, `src/vulkan_common.{h,cpp}` conventions, schema versioning, and research-validity invariants (`docs/research_validity_audit.md`, `docs/result_schema.md`, `docs/contention_methodology.md`, `docs/kv_workload_model.md`).

### Non-Negotiable Global Rules
1. **Fail-before-write:** Any failed verification MUST throw/exit **5** before writing `metadata.json`. Never weaken oracle tolerances or skip checks.
2. **Never use llvmpipe for paper measurements:** All GPU benchmark and sweep scripts MUST explicitly select the AMD Radeon 780M (`--vulkan-device 0`) and abort if the selected Vulkan device type is CPU/`llvmpipe`.
3. **Never fabricate or silently clean data:** Never interpolate missing CSV rows, never drop outliers (count IQR outliers only), never overwrite checked-in `samples/`, and always label NMC results explicitly as **Modeled NMC**.
4. **Memory safety on 13.7 GiB UMA host:** Respect heap pre-flight checks and cap staged-mode KV sweeps so total allocation (operands + staging) stays safely under 4 GiB.
5. **Zero regressions:** Both Vulkan-ON and Vulkan-OFF builds must compile with 0 warnings and pass all `ctest` and Python tests at every stage gate.

---

## Stage 0: Local Repository & M4/M5 Verification Audit (Must Pass Before M6)
Inspect the current repo (HEAD >= `9c2bab6`) and verify all five checks. Fix any defect before moving to Stage 1:
1. Build both Vulkan-ON and Vulkan-OFF configurations (`-DCMAKE_BUILD_TYPE=RelWithDebInfo`), run `ctest`, `pytest`, and `python3 analysis/tests/run_pipeline_check.py`.
2. Confirm `README.md` and `docs/environment_report.md` accurately identify Ryzen 7 250 as **Zen 4** (not Zen 5) and that `LICENSE` exists at repo root.
3. Verify `objdump -d build/uma-bench` emits `vcvtph2ps` inside the `f16c` KV scoring hot loop and confirm `--fp16-conv f16c` achieves a clear speedup over `--fp16-conv scalar`.
4. Measure `kv_scan` kernel bandwidth (`pool_bytes / kernel_ms`) on `llama3_8b_4k` (zero-copy, `--vulkan-device 0`). **If `kv_scan` achieves < 75% of `B_gpu_peak` (40.5 GB/s, i.e., < 30.4 GB/s), optimize `shaders/kv_scan.comp` (e.g., `uvec4` 16-byte coalesced loads and workgroup size 256) and re-verify oracle match before proceeding.**
5. Verify `analysis/umb_analysis/roofline.py` flags no `eta_gpu > 1.05` anomalies across all 5 GPU KV ops in both `zero-copy` and `staged` modes.

Report the Stage 0 audit table (with exact measured numbers) before editing M6 files.

---

## Stage 1: Milestone M6 — KV Operations Under UMA Contention
Extend the existing contention engine (`src/contention.cpp`, `include/umembench/contention.h`, `src/cli.cpp`, `src/serialize.cpp`) so KV-cache operations can execute under realistic concurrent CPU+GPU UMA contention:

1. **Contention KV Mode:**
   - Support running any of the 7 CPU KV ops (`scan`, `scoring`, `topk`, `gather`, `compact`, `quant`, `metadata`) as the primary CPU stream against a sustained GPU background aggressor (`sequential-read` or `random-read`, 64 MiB–256 MiB, simulating concurrent decode weight/KV streaming).
   - Support running any of the 5 GPU KV ops (`scan`, `scoring`, `gather`, `compact`, `quant`, `--gpu-memory zero-copy`, `--vulkan-device 0`) as the primary GPU stream against a sustained pinned CPU background aggressor (`sequential-read` or `random-read`, 4 or 8 threads).
   - Accept `--kv-profile`, `--kv-tokens`, `--kv-selectivity`, `--fp16-conv`, `--pin physical`, and `--vulkan-device`.
2. **Preserve Full Contention Methodology:**
   - Run all 3 conditions (`primary_only`, `aggressor_only`, `concurrent`) in randomized order (`--order-seed`), `--sets >= 3`, `--cooldown-ms 1000`, dual-barrier rendezvous (`warmup_wait_us`, `measured_skew_us`), 2 ms clock sampling, thermal/RAPL sampling, and clock-accounting decomposition (`clock_expected_slowdown`, `unexplained_slowdown`).
   - Run full KV reference verification on every KV pass (fail-before-write, exit code 5).
   - Extend `contention-ratios.csv` / `contention.json` additively (schema `1.2` -> `1.3` if new columns are added; keep backward compatibility with existing `samples/contention/`).
3. **Tests (`tests/test_contention.cpp`):**
   - Add automated tests for CPU-KV-vs-GPU-aggressor and GPU-KV-vs-CPU-aggressor config validation, schema serialization, verification failure handling (exit 5), and clock-decomposition math.
4. **Sweep Script (`scripts/kv_contention_matrix.sh`):**
   - Run representative cache-fit (1024 tokens) and DRAM-bound (16384 tokens) points at low (5%) and high (25%) selectivity for CPU KV ops vs. GPU sequential/random aggressor, plus GPU KV ops vs. CPU aggressor.

**Stage 1 Gate:** Build (Vulkan ON/OFF, 0 warnings), `ctest` passes, and a smoke run of `uma-bench contention` with `kv:scan` and `kv:gather` passes verification with non-zero slowdown and valid clock decomposition.

---

## Stage 2: Milestone M7 — Parameterized Modeled NMC Engine & IEEE CAL Figures
Build the analytical break-even and publication plotting layer inside `analysis/umb_analysis/`:

1. **Modeled NMC Engine (`analysis/umb_analysis/nmc_model.py`):**
   - Ingest verified M4 (CPU sweeps), M5 (GPU baseline + GPU KV sweeps + roofline), and M6 (KV contention) CSVs/JSONs.
   - Compute parameterized **Modeled NMC** execution time for every KV op `o`:
     `T_nmc_ms(o) = T_launch_ms + max(total_bytes / (alpha_o * m_bw * B_host_peak), flops / F_nmc) * 1e3`
   - Parameter sweep grid:
     - Bank-level internal bandwidth multiplier `m_bw in {2.0, 4.0, 8.0}` relative to `B_host_peak` (`B_gpu_peak` from hardware baseline).
     - Launch/coordination latency `T_launch_us in {1.0, 5.0, 20.0}` us.
     - Irregular-access efficiency `alpha_o`: `1.0` for coalesced streaming ops (`scan`, `scoring`, `quant`); empirically anchored sensitivity range `alpha_o in {0.25, 0.50, 0.75}` (and calibrated from measured `random-read / sequential-read` ratio) for irregular ops (`gather`, `compact`, `topk`, `metadata`).
     - Compute ceiling `F_nmc`: conservative near-memory ALU tier (`0.1 * F_gpu_peak` and `0.25 * F_gpu_peak`) to capture compute-vs-bandwidth shifts in `scoring` and `quant`.
   - Compute exact break-even working-set size `S*` (tokens & MiB) and selectivity `rho*` for:
     - Empirical CPU vs. Empirical iGPU (zero-copy and staged) vs. GPU Roofline — isolated and under UMA contention.
     - Best Empirical Host (`min(T_cpu, T_gpu_zc)`) vs. Modeled NMC across `(m_bw, T_launch_us)`.
   - **Mandatory Boundary-Collapse Unit Tests (`analysis/tests/test_nmc_model.py`):**
     - Setting `m_bw = 1.0`, `alpha_o = 1.0`, `T_launch_ms = T_dispatch_min`, `B_host_peak = B_gpu_peak`, `F_nmc = F_gpu_peak` MUST equal `T_roofline_total_ms` within `1e-9`.
     - Monotonicity checks: `T_nmc_ms` strictly decreases with higher `m_bw` and strictly increases with higher `T_launch_us` and larger `total_bytes`.
     - Strict label check: every emitted NMC CSV column/table/plot title contains `"Modeled NMC"`.

2. **Four Publication-Ready IEEE CAL Vector PDFs (`analysis/umb_analysis/paper_figures.py`):**
   - Strictly sized for IEEE two-column layout (`3.5 in` single-column or `7.16 in` double-column, >= 8 pt fonts, colorblind-safe Okabe-Ito palette, crisp legends, zero clipped/overlapping text, saved as `.pdf` + `.png` preview):
     1. `fig1_op_taxonomy_efficiency.pdf` (double-column): All 7 KV ops latency & effective bandwidth across working-set sizes (256 -> 65536 tokens), showing CPU (F16C vs scalar callout), Vulkan zero-copy, Vulkan staged, GPU roofline floor, and the `B_gpu_peak * T_dispatch_min` (~2.41 MiB) dispatch knee.
     2. `fig2_cpu_vs_gpu_breakeven.pdf` (single-column): Break-even phase diagram (working-set size vs. selectivity `rho`) mapping empirical CPU-wins vs. iGPU-wins regions (zero-copy vs. staged boundary shift).
     3. `fig3_uma_contention_shift.pdf` (single-column): Isolated vs. UMA-contended slowdown and break-even shift (`S*`) across KV ops, explicitly stacked into `clock_expected_slowdown` (APU power sharing) vs. `unexplained_slowdown` (memory/fabric contention) with 95% bootstrap CIs.
     4. `fig4_nmc_breakeven_regions.pdf` (double-column): **Modeled NMC** placement decision map across `(m_bw, T_launch_us)` and working-set size, showing where streaming ops (`scan`, `scoring`, `quant`) flip to Modeled NMC while small/irregular ops (`metadata`, `topk`, low-selectivity `gather`) stay CPU-optimal.

3. **Automated Paper Dataset Audit (`analysis/tests/audit_paper_dataset.py`):**
   - Validates any paper dataset directory and emits `paper_audit.json` + `paper_summary.json` (headline metrics ready to cite in LaTeX):
     - Zero failed verifications (`verify_ok == 1` for 100% of runs).
     - Zero `llvmpipe` / CPU-fallback GPU runs.
     - Zero NaN/negative durations or `eta_gpu > 1.05` anomalies.
     - Reports per-series CV, thermal/clock drift warnings (>5% clock drop flagged explicitly), and deterministic regeneration check.

---

## Stage 3: End-to-End Paper Dataset Scripts & Artifact Readiness
1. Create `scripts/run_paper_dataset.sh <out_dir>`:
   - Checks AC power status and logs CPU governor/EPP/kernel/git commit (warns loudly if on battery or `powersave`, does not fake values).
   - Runs in sequence into `<out_dir>`:
     a. GPU baseline (`B_gpu_peak`, `T_dispatch_min`, `F_gpu_peak`) on `--vulkan-device 0`.
     b. CPU peak baseline (`sequential-read` & `random-read`, `--pin physical`, 1 and 8 threads).
     c. Full M4 CPU KV sweep (`--pin physical`, `--fp16-conv f16c`, plus `scalar` comparison on `scoring`/`quant`, tokens `256,1024,4096,16384,32768,65536`, selectivities `0.01,0.05,0.10,0.25,0.50`).
     d. Full M5 Vulkan KV sweep (`--vulkan-device 0`, `zero-copy` + `staged` within safe memory cap) over the same token/selectivity grid.
     e. Full M6 KV contention matrix (`--pin physical`, `--vulkan-device 0`, `--sets 3`, `--cooldown-ms 1000`).
2. Create `scripts/reproduce_paper.sh <dataset_dir> <paper_out_dir>`:
   - Regenerates all tables, `paper_summary.json`, `paper_audit.json`, and all 4 vector PDF figures purely from `<dataset_dir>` without touching hardware.
3. Update `docs/roadmap.md`, `docs/known_limitations.md`, `docs/reproduction_guide.md`, and `README.md` to document M6, M7, and exact reproduction commands.
4. Run full verification (`ctest` on both builds, `pytest`, `run_pipeline_check.py`, plus a fast end-to-end smoke run of `run_paper_dataset.sh --smoke` -> `reproduce_paper.sh` -> `audit_paper_dataset.py`).

**Do NOT git-tag `v1.0-cal` or push yet.** Stop after Stage 3 passes and print:
1. Stage 0 audit numbers (`B_gpu_peak`, `T_dispatch_min`, `kv_scan` % peak, `f16c` vs `scalar` speedup).
2. Full test suite pass counts (C++ + Python + pipeline + NMC boundary tests).
3. Exact commands for me to run the final AC-powered `performance`-governor paper dataset sweep and generate the 4 PDFs.