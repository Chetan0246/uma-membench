# Sample experiment — how to reproduce it

`cpu-sweep/` contains a real, unedited experiment set produced by this tool:

```
samples/cpu-sweep/
├── sample-seq-read-32.00-KiB/  … -1.00-MiB/  … -16.00-MiB/  … -256.00-MiB/
├── sample-chase-32.00-KiB/     … -1.00-MiB/  … -16.00-MiB/  … -256.00-MiB/
├── sample-random-read-t8/      256 MiB, 8 threads
├── sample-rmw-t4/              64 MiB, 4 threads
└── sweep-summary.csv           one row per experiment (from the last sweep)
```

Each directory holds `metadata.json`, `raw.csv` and `summary.csv` exactly as the tool writes them.
The machine was the reference platform (Ryzen 7 250, Fedora 44, kernel 7.3.3, GCC 16.2.1); its full
description is inside every `metadata.json` under `hardware` and `software`.

## Regenerate it

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
ninja -C build

rm -rf samples/cpu-sweep && mkdir -p samples/cpu-sweep

# 1. sequential read across the cache hierarchy into DRAM
./build/uma-bench cpu --workload sequential-read --sweep 32KiB,1MiB,16MiB,256MiB \
    --threads 1 --repetitions 10 --out samples/cpu-sweep --experiment-id sample-seq-read

# 2. dependent-load latency over the same footprints
./build/uma-bench cpu --workload pointer-chase --sweep 32KiB,1MiB,16MiB,256MiB \
    --threads 1 --repetitions 10 --out samples/cpu-sweep --experiment-id sample-chase

# 3. one multi-threaded random-read point (latency-bound access)
./build/uma-bench cpu --workload random-read --size-mb 256 --threads 8 --repetitions 10 \
    --out samples/cpu-sweep --experiment-id sample-random-read-t8

# 4. one read-modify-write point (traffic counts read + write)
./build/uma-bench cpu --workload sequential-rmw --size-mb 64 --threads 4 --repetitions 10 \
    --out samples/cpu-sweep --experiment-id sample-rmw-t4
```

## Check it

```sh
# Statistics recomputed from raw.csv must match summary.csv (cross-language check)
PYTHONPATH=python python3 -m uma_membench verify samples/cpu-sweep

# Human-readable table
PYTHONPATH=python python3 -m uma_membench summary samples/cpu-sweep

# Figures (needs matplotlib)
PYTHONPATH=python python3 -m uma_membench plot samples/cpu-sweep \
    --metric latency_ns_per_access --out /tmp/latency.png
PYTHONPATH=python python3 -m uma_membench plot samples/cpu-sweep \
    --metric effective_bandwidth_gbps --out /tmp/bandwidth.png
```

## What the saved data shows, and what it does not

* `sample-seq-read-*`: medians **95.1 / 75.2 / 53.7 / 24.3 GB/s** for 32 KiB → 256 MiB (cv 0.20 /
  0.03 / 0.17 / 0.04), i.e. the cache hierarchy appears from measurement alone. Re-running this on
  the same machine gives values within ~10-20 % at the cache-resident points; nothing pins
  frequency or affinity here.
* `sample-chase-*`: **1.27 / 10.45 / 49.0 / 104.3 ns** per dependent load (cv 0.25 / 0.03 / 0.15 /
  0.009). These are latency measurements; the tool reports no GB/s for them on purpose.
* `sample-random-read-t8` and `sample-rmw-t4` are one-point multi-threaded examples (8 and 4
  threads).
* The `prepare` rows hold allocation/initialization cost, the `finalize` rows hold the verification
  result (`verify_ok = 1`) — neither is included in `summary.csv`.
* The numbers describe **this machine in this session**. They are not a baseline for other
  hardware, and nothing in the tool assumes them: re-running on a different machine produces a
  different `metadata.hardware` and different values, and `docs/experiment_methodology.md`
  explains exactly which bytes each metric counts.

## Regenerating on another machine

Nothing needs editing. The binary records its own `hardware`, `software` and `march`, and
`sweep-preset caches` derives sizes from the caches it discovers:

```sh
./build/uma-bench cpu --workload sequential-read --sweep-preset caches --threads 1 \
    --out results --experiment-id "$(hostname)-seq-read"
```

---

# Contention sample (`samples/contention/`)

`samples/contention/` holds a real run of the concurrency matrix: eight scenarios, each with its
own directory containing `contention.json`, `contention-summary.csv`, `contention-ratios.csv`
and one experiment directory per condition (`*-cpu_only-setN`, `*-gpu_only-setN`,
`*-concurrent-setN`). `matrix.csv` / `matrix.png` aggregate the scenarios.

Reproduce everything (takes about 70 s on the reference machine):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo && ninja -C build
./scripts/contention_matrix.sh ./build/uma-bench samples/contention
```

Reproduce one scenario with explicit flags, as documented in
`docs/contention_methodology.md` §10:

```sh
./build/uma-bench contention --cpu-workload sequential-read --cpu-size 64MiB --threads 4 \
    --gpu-workload strided-read --gpu-size 64MiB --gpu-stride 8B \
    --warmup 3 --repetitions 10 --sets 2 --cooldown-ms 800 --order-seed 11 \
    --scenario seq-cpu__seq-gpu --out samples/contention/threads4-seq-cpu__seq-gpu --force
```

Analyse:

```sh
PYTHONPATH=python python3 -m uma_membench contention-summary samples/contention/threads4-seq-cpu__seq-gpu
PYTHONPATH=python python3 -m uma_membench contention-summary samples/contention/latency-cpu__seq-gpu --robust
PYTHONPATH=python python3 -m uma_membench contention-matrix  samples/contention --out-png /tmp/matrix.png
PYTHONPATH=python python3 -m uma_membench contention-plot    samples/contention/threads4-seq-cpu__seq-gpu \
    --kind ratios --out /tmp/ratios.png
```

Reading rules that matter more than the numbers:

* the ratios are **associations**; no PMU counters were available, so nothing is attributed to the
  DRAM controller (see `docs/contention_methodology.md` §6);
* check `clocks_during_measured_window` in each condition's `metadata.json` before interpreting a
  ratio — a GPU ratio below 1.0 in this sample coincides with a higher iGPU clock;
* no outlier was removed: `raw.csv` keeps every measured repetition, and `--robust` produces a
  separate table that names its IQR rule.

---

# KV sample (`samples/kv/`)

15 runs on the Llama-3-8B-shaped geometry (256 MiB pool, 8192 blocks × 32 KiB, fp16 storage):
all seven operations, three block-access patterns, an fp32-storage comparison and a 1/2/4/8-thread
scan. Each experiment directory holds `metadata.json` (with the `kv` block: geometry, selection,
useful/total traffic, validation status, prepare timings), `raw.csv` (every repetition plus
`prepare`/`finalize` rows) and `summary.csv`. `kv-summary.csv` and three plots aggregate the set.

Reproduce:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo && ninja -C build
./scripts/kv_matrix.sh ./build/uma-bench samples/kv
```

One run with explicit flags (no profile):

```sh
./build/uma-bench kv --op gather --tokens 4096 --layers 32 --kv-heads 8 --head-dim 128 \
    --dtype fp16 --block-tokens 16 --selection-ratio 0.05 --access random \
    --threads 8 --warmup 3 --repetitions 10 --out samples/kv --name kv-gather-manual
```

Analyse:

```sh
PYTHONPATH=python python3 -m uma_membench kv-summary samples/kv
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind ops --out /tmp/ops.png
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind patterns --out /tmp/patterns.png
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind threads --out /tmp/threads.png
```

Reading rules:

* every run matches its single-threaded reference (`validation.result = "match"`); a mismatch would
  exit 5 and leave no `metadata.json`;
* `useful_bytes` and `total_traffic_bytes` are equal for every operation except `quant_dequant`,
  where the difference is the int8 intermediate;
* `block_scoring` on fp16 storage is **conversion-bound** (5.7 GB/s) — the same op on fp32 storage
  reaches 22.2 GB/s, which is why the doc does not call the fp16 number a memory rate;
* nothing in this directory is a claim about a real model's KV behaviour; the profiles match shapes
  and the values are synthetic (`docs/kv_workload_model.md` §10).
