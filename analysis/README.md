# Analysis pipeline (pandas + matplotlib)

Turns UMA-MemBench result directories into tables, figures, a Markdown report and a
machine-readable JSON summary.

```sh
python3 analysis/analyze.py --input results/ --output reports/
```

| Option | Meaning |
|---|---|
| `--input DIR` | results root (default `results`); every directory containing `metadata.json` + `raw.csv` is loaded, recursively |
| `--output DIR` | report root (default `reports`) |
| `--include-synthetic` | include experiments marked `synthetic: true` (they stay banner-flagged) |
| `--dpi N` | figure resolution (default 150) |
| `--no-figures` | tables + report only |
| `--max-table-rows N` | rows per table inside `report.md` (CSVs keep everything) |

Requirements: `pandas`, `numpy`, `matplotlib` (`analysis/requirements.txt`). This is the only
part of the project that needs the scientific stack; the C++ engine and
`python/uma_membench` remain dependency-free.

## What is generated

```
reports/
├── report.md              full report (setup, configuration, workloads, methodology,
│                           results, limitations, reproduction, inventory appendix)
├── summary.json           machine-readable summary (provenance, comparisons, figures,
│                           missing analyses, limitations, reproduction commands)
├── metrics_summary.csv    one row per (experiment, backend, metric) with n/mean/median/
│                           stdev/min/max/p05/p95/p99/cv/outliers_iqr
├── inventory.csv          one row per experiment (configuration + what it contains)
├── variability.csv        per-repetition spread, with every raw value preserved
├── figure_index.csv       which figure used which experiment ids, and why any were skipped
├── comparison_*.csv       one file per derived comparison (per provenance group when >1)
└── figures/
    ├── 01_working_set_vs_throughput.png
    ├── 02_working_set_vs_latency.png
    ├── 03_sequential_vs_random.png
    ├── 04_stride_vs_throughput.png
    ├── 05_threads_vs_throughput.png
    ├── 06_backend_comparison.png          CPU-only vs GPU-only vs concurrent
    ├── 07_interference.png                slowdown, combined rate, interference ratio
    ├── 08_kv_operations.png               useful vs total traffic, top-k latency, quant error
    ├── 09_run_to_run_variability.png      box plots of the raw repetitions
    └── 10_analysis_coverage.png           which analyses this dataset supports
```

## Rules the pipeline enforces

1. **Statistics come from raw data**: `raw.csv`, `phase == measured`, `thread_id == -1`.
   Setup (`alloc_ms`, `init_ms`, `reference_ms`) and verification (`verify_ms`, `verify_ok`)
   rows never enter a statistic.
2. **Nothing is dropped**: every measured repetition is in `metrics_summary.csv` (as `n`,
   min/max/percentiles) and in `variability.csv` as a semicolon-separated list. The IQR
   outlier *count* is reported next to the statistics; outliers are never removed.
3. **Configurations are never mixed**: each experiment carries a provenance key hashed from
   CPU model, kernel, `-march`, compiler, build type, governor/EPP and GPU driver. Tables
   carry `provenance`; figures are built per group and suffixed `--<key>` when several exist.
4. **Missing data is stated, not filled**: each analysis is either produced or reported as
   *insufficient data* with the concrete reason (e.g. "needs at least 2 experiments differing
   in working_set_bytes … found 1"). `10_analysis_coverage.png` visualises the matrix.
5. **Series vary one field**: a working-set plot groups by workload/backend/threads/stride, so
   a stride sweep cannot be drawn as a vertical line inside it.
6. **Synthetic data is opt-in and labelled**: excluded unless `--include-synthetic`; then the
   report starts with a warning banner and every table row says `synthetic=True`.
7. **No units-free axes**: every axis states its unit (GB/s = 10⁹ B/s, ns, µs, MiB, bytes,
   threads), and the byte definition used for a rate is quoted in the report.

## Tests

```sh
python3 analysis/make_synthetic_dataset.py       # regenerate the labelled demo dataset
python3 -m unittest discover -s analysis/tests   # 20 tests
```

The tests run against `analysis/tests/data/SYNTHETIC_DEMO` (two provenance groups, 38
experiments, formula-generated) so they need no measurements on the machine; tests that use
`samples/` (the repository's real saved runs) are skipped when those are absent.

## Typical invocations

```sh
# the repository's saved real samples
python3 analysis/analyze.py --input samples/ --output reports/

# a single scenario
python3 analysis/analyze.py --input samples/contention/threads4-seq-cpu__seq-gpu --output /tmp/r

# the labelled synthetic demo (explicit opt-in)
python3 analysis/analyze.py --input analysis/tests/data/SYNTHETIC_DEMO \
    --output /tmp/synthetic --include-synthetic
```
