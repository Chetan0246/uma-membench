# Reproduction guide

How to rebuild UMA-MemBench, verify it, regenerate every published artefact, and check that a
reported number really came from the run it claims. Commands are copy-pasteable on the reference
platform (Fedora 44, GCC 16.2.1, CMake 4.3.0, Vulkan loader 1.4.341, `glslc`); see
`docs/environment_report.md` for the full discovery.

Nothing in this guide depends on network access, and no raw result file is ever rewritten by it.

---

## 0. Prerequisites

| Need | Check | Notes |
|---|---|---|
| C++20 compiler | `g++ --version` | verified with GCC 16.2.1; Clang untested here |
| CMake ≥ 3.20, Ninja | `cmake --version`, `ninja --version` | |
| Python ≥ 3.10 + pandas/matplotlib/numpy | `python3 -c "import pandas, matplotlib, numpy"` | only for the analysis pipeline (`analysis/requirements.txt`) |
| Vulkan loader + headers + `glslc` | `pkg-config --modversion vulkan`, `command -v glslc` | optional; without them the build is CPU-only |
| Linux sysfs/procfs | — | hardware discovery is Linux-specific by design |

## 1. Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C build
```

Pinned, recorded build settings:

* `-march` is explicit (`UMB_MARCH`, default `x86-64-v3`). `native` is **refused** because it is not
  reproducible across machines. (This host is a Zen 4 Hawk Point part, family 19h / model 0x75, so
  GCC resolving `native` to `znver4` is correct.)
* The engine compiles at `-O3` regardless of `CMAKE_BUILD_TYPE`; the value is recorded in
  `metadata.software.cxx_flags` of every run.
* CPU-only build (always supported): `cmake -S . -B build-cpu -DUMB_ENABLE_VULKAN=OFF && ninja -C build-cpu`.

Sanity output after configure:

```
-- Vulkan backend: ENABLED (loader 1.4.341, shader compiler /usr/bin/glslc)
```

## 2. Verify the instrument before producing results

```sh
ctest --test-dir build --output-on-failure          # 117 C++ cases + analysis pipeline
python3 -m unittest discover -s analysis/tests      # 24 analysis cases
python3 -m unittest discover -s python/tests        # 19 stdlib-reader cases
```

The C++ suite includes the audit regression tests
(`tests/test_parallel_reps.cpp`, `tests/test_metadata_consistency.cpp`); the analysis suite includes
the matched-configuration and reproduction-command checks. A GPU validation is part of every run
(the fold is compared with the host reference), so a green suite also means the GPU path is intact on
this machine.

Also confirm what the tool can see before trusting it:

```sh
./build/uma-bench --print-hardware
./build/uma-bench --list-backends
```

## 3. Regenerate the published artefacts

Everything committed under `samples/` and `reports/` is reproducible from two scripts.

```sh
# CPU working-set / stride / thread sweeps, latency sweep, access-pattern triple
./scripts/sweep.sh ./build/uma-bench results/cpu

# concurrency matrix (8 scenarios × cpu_only/gpu_only/concurrent, 2 sets each)
./scripts/contention_matrix.sh ./build/uma-bench samples/contention

# KV matrix (7 operations + patterns + fp16/fp32 + thread scaling)
./scripts/kv_matrix.sh ./build/uma-bench samples/kv

# KV size x selectivity sweep, pinned to physical cores (M4.4)
TOKENS=256,1024,4096 SELECTIVITY=0.01,0.05,0.25 \
    ./scripts/kv_cpu_sweep.sh ./build/uma-bench samples/kv-sweep

# the full analysis report from whatever is in samples/
python3 analysis/analyze.py --input samples/ --output reports/
```

The scripts write only into the directory you pass; `--force` is used internally where a run
replaces an existing experiment id. Expected shape of the regenerated report (this platform):
76 experiments, 1 provenance group, 8/8 analyses available, 12 CSVs, 10 PNGs.

### 3a. The paper dataset (M6 + M7)

The IEEE CAL artefact is produced by two commands, in this order. The first one touches the
hardware (hours on a full grid, minutes with `--smoke`); the second one touches nothing and
rebuilds every table, figure and audit from the stored dataset.

```sh
# 1. measure: GPU baseline, CPU peak, M4 CPU KV sweep, M5 Vulkan KV sweep, M6 KV contention
#    (records AC/battery, governor/EPP, kernel and git commit; refuses llvmpipe)
./scripts/run_paper_dataset.sh results/paper_dataset

# 2. regenerate every paper artefact from the dataset alone
./scripts/reproduce_paper.sh results/paper_dataset reports/paper
```

`--smoke` runs a reduced grid (3 token counts, 2 selectivities, one contention aggressor) in
a few minutes; it exercises the whole path and is what CI runs:

```sh
./scripts/run_paper_dataset.sh /tmp/paper_smoke --smoke
./scripts/reproduce_paper.sh /tmp/paper_smoke /tmp/paper_smoke/paper
python3 analysis/tests/audit_paper_dataset.py /tmp/paper_smoke --out /tmp/paper_smoke/paper
```

`reports/paper/` then contains:

| File | What it is |
|---|---|
| `paper_audit.json` | every check on the dataset (verification, devices, durations, `eta_gpu <= 1.05`, CV, >5 % clock drift) and its verdict |
| `paper_summary.json` | headline metrics ready to cite (B_gpu_peak, T_dispatch_min, fp16 decode speedup, kv_scan fraction of peak, contention medians), each with its source |
| `modeled_nmc_*.csv` | the Modeled NMC tables; every model-derived column is prefixed `Modeled NMC` |
| `paper_tables.md` | the same tables as Markdown, with the dataset and versions recorded |
| `fig1..fig4` `.pdf` + `.png` | the four figures, exactly 3.5 in (fig2, fig3) or 7.16 in (fig1, fig4) wide |

Nothing in `reports/paper/` requires the hardware again: `reproduce_paper.sh` reads only
`metadata.json`, `raw.csv`, `gpu_baseline.json` and `contention.json`. Running it twice on the
same dataset produces byte-identical Modeled NMC tables (checked by the audit).

## 4. Reproduce a single published experiment

Every `metadata.json` is a complete description of its run, and the generated report contains a
reconstructed command for each experiment (`report.md` §7, and `summary.json` →
`reproduction.experiments`). Extract them without touching the report:

```sh
python3 - <<'PY'
import json
d = json.load(open("reports/summary.json"))
for item in d["reproduction"]["experiments"][:5]:
    print(item["experiment_id"])
    print("   ", item["command"])
PY
```

The commands include the settings that define the run (`--size`, `--stride`, `--threads`, `--seed`,
`--repetitions`, `--selected-blocks` or `--selection-ratio`, `--sets`, `--max-size`, `--force`) so
the rerun is a like-for-like comparison. Add `--out <dir>` to keep it away from the original.

Two configuration fields are *not* printed by the reconstruction but are recorded in metadata, so
add them by hand when they matter: `--pin` (`metadata.cpu_pin.policy`) and `--fp16-conv`
(`metadata.kv.fp16_conv`). Both now appear in the experiment id, so a mismatched rerun lands in a
different directory instead of overwriting the original.

By hand, from the metadata:

```sh
jq -r '.workload | "\(.cli_name) \(.working_set_bytes) \(.stride_bytes) \(.threads) \(.measured_repetitions) \(.seed)"' \
    samples/cpu-sweep/*/metadata.json | head -3
```

## 5. Check that a reported number came from that run

Three independent checks, from cheapest to strongest:

```sh
# 1. statistics in summary.csv are reproducible from raw.csv
PYTHONPATH=python python3 -m uma_membench verify samples/cpu-sweep/<experiment-id>

# 2. the run's own correctness verdict (read-model/GPU fold or content scan)
jq -r '.kv.validation.result // "n/a"' samples/kv/*/metadata.json | sort | uniq -c
awk -F, '$3=="finalize" {print $12, $13}' samples/cpu-sweep/*/raw.csv | sort | uniq -c

# 3. the analysis pipeline recomputes everything from raw rows
python3 analysis/analyze.py --input samples/ --output /tmp/recheck
diff <(sort reports/metrics_summary.csv) <(sort /tmp/recheck/metrics_summary.csv) | head
```

The third command should show no differences except the report metadata (`generated_at`). Any
difference in a measured value means either the input changed or a code change altered the
statistics — both are worth investigating before quoting a number.

## 6. Reproduce the environment claims

```sh
cat docs/environment_report.md            # what was discovered, and how
./build/uma-bench --print-hardware        # re-discover now and compare
jq -r '.hardware.cpu.scaling_governor, .hardware.cpu.energy_performance_preference,
       .software.march, .software.compiler' samples/cpu-sweep/*/metadata.json | sort -u
```

If the governor, `-march`, kernel or GPU driver differ from what is recorded, the analysis pipeline
treats the runs as a **different provenance group** and will not aggregate them.

## 7. Rebuild the analysis environment

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r analysis/requirements.txt
python3 analysis/analyze.py --input samples/ --output reports/
```

The C++ engine and `python/uma_membench` need no packages; only `analysis/` does.

## 8. Test the pipeline without any measurements

```sh
python3 analysis/make_synthetic_dataset.py          # writes analysis/tests/data/SYNTHETIC_DEMO
python3 analysis/analyze.py --input analysis/tests/data/SYNTHETIC_DEMO \
    --output /tmp/synthetic --include-synthetic
```

The dataset is formula-generated and labelled everywhere (directory names, `synthetic: true`, a
report banner, a `synthetic=True` column). It is excluded by default; passing
`--include-synthetic` is the only way to see it, and it can never be mistaken for hardware data.

## 9. Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| `Vulkan backend: DISABLED` at configure | no loader or no `glslc` | install `vulkan-loader-devel` + `glslc`, or accept a CPU-only build |
| `error: output directory already exists` | same experiment id run twice | add `--force`, or change `--out` |
| `run requires X but only Y is available` | memory policy (75 % of `MemAvailable`) | lower `--size`, or raise `--max-size` deliberately |
| `verification failed` / exit 5 | the run did not touch its memory as defined | do **not** use the numbers; investigate with `--no-validate` only to compare |
| `figure failed: …` in `figure_index.csv` | a plotting dependency/column issue | the report still lists the gap; the figure is skipped, never faked |
| analysis says *insufficient data* | the dataset lacks the configurations a comparison needs | run the missing configurations; the reason names them |
| `MISMATCH … in verify` | `summary.csv` and `raw.csv` disagree | report it; do not hand-edit results |

## 10. What to cite

When quoting a number, include the experiment id, the byte definition (from
`metadata.workload.bytes_transferred_definition` or `metadata.kv.traffic.definition`), `n`, `cv`,
and the recorded clock state. The generated report does this automatically; `docs/known_limitations.md`
lists what may not be claimed (DRAM traffic, real-model KV behaviour, cross-machine generality).
