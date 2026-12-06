# Result schema

Three files per experiment, in `<out>/<experiment_id>/`:

| File | Format | Role |
|---|---|---|
| `metadata.json` | JSON | Everything about the run except the numbers themselves: identity, hardware, software, backend, workload parameters, and the summary statistics. **Written last** — its presence marks a completed experiment. |
| `raw.csv` | CSV, long format | One row per (phase, repetition, thread, metric). The measurements. |
| `summary.csv` | CSV, long format | One row per (scope, thread, metric): statistics over the measured repetitions only. |

All three are written to `<name>.tmp` and then `rename()`d, so a crash never leaves a truncated
file under a final name, and `metadata.json` never exists for an incomplete run.

Schema version: **`metadata.schema.version = "1.6"`**. Version history: `1.0` (M0), `1.1` (CPU
engine: workload vocabulary, phases, byte definitions), `1.2` (contention: per-row backend,
`contention` block), `1.3` (KV module: `kv` block, `total_traffic_gbps`, `verify_ms`), `1.4` (M4:
`cpu_pin` block, `kv.fp16_conv`, `contention.sets`), `1.5` (M5.1: device-side
timestamps, `kernel_ms`/`e2e_ms`/`dispatch_overhead_ms`/`transfer_ms`), `1.6` (M6: a KV operation as
the contention primary stream — `contention.primary_stream`/`secondary_stream` and the
`contention.kv` block). All changes are additive or renames, described
in §5; the meaning of a stored value never changes silently, and `raw.csv` has not needed a new
column since 1.2.

---

## 1. `metadata.json`

```jsonc
{
  "schema": {
    "name": "uma-membench/metadata",
    "version": "1.0",
    "generator": "umembench"
  },

  "experiment": {
    "id": "sweep-latency_chase-4MiB",          // string, [A-Za-z0-9._-]+
    "name": "experiment",                      // config `name`, free text
    "started_utc": "2026-12-05T15:32:47.219255Z",   // ISO-8601, UTC, µs
    "finished_utc": "2026-12-05T15:32:48.094112Z",
    "wall_seconds": 0.874,
    "seed": 12345,                             // integer
    "status": "complete"                       // always "complete"; incomplete runs have no file
  },

  "hardware": {
    "hostname": "fedora",
    "machine": "x86_64",
    "os": "Fedora Linux 44 (KDE Plasma Desktop Edition)",
    "kernel": "7.3.3-200.fc44.x86_64",
    "boot_id": "8b1f...",                      // distinguishes sessions on one machine
    "kernel_cmdline": "BOOT_IMAGE=... amdgpu.gttsize=11264",
    "allowed_cpus": "16",                      // sched_getaffinity size

    "cpu": {
      "vendor_id": "AuthenticAMD",
      "model_name": "AMD Ryzen 7 250 w/ Radeon 780M Graphics",
      "family": "25", "model": "117", "stepping": "2",   // as text: no assumptions
      "logical_cpus": 16, "physical_cores": 8, "threads_per_core": 2,
      "scaling_driver": "amd-pstate-epp",
      "scaling_governor": "powersave",
      "energy_performance_preference": "balance_performance",
      "boost": "1",
      "min_freq_khz": "1100334", "max_freq_khz": "3301000",              // policy window
      "cpuinfo_min_freq_khz": "419000", "cpuinfo_max_freq_khz": "5135000", // hardware range
      "microcode": "",                         // "" when not readable (root-only on some hosts)
      "caches": [
        { "level": "L1d", "type": "Data",        "size_bytes": 32768,
          "coherency_line_bytes": 64, "shared_cpu_list": "0-1", "instances": 8 },
        { "level": "L1i", "type": "Instruction", "size_bytes": 32768,
          "coherency_line_bytes": 64, "shared_cpu_list": "0-1", "instances": 8 },
        { "level": "L2",  "type": "Unified",     "size_bytes": 1048576,
          "coherency_line_bytes": 64, "shared_cpu_list": "0-1", "instances": 8 },
        { "level": "L3",  "type": "Unified",     "size_bytes": 16777216,
          "coherency_line_bytes": 64, "shared_cpu_list": "0-15", "instances": 1 }
      ],
      "isa_flags": ["fpu", "vme", "..."]       // verbatim /proc/cpuinfo flags
    },

    "memory": {
      "total_bytes": 15316938752,
      "available_bytes": 9313329152,
      "swap_total_bytes": 8589930496,
      "transparent_hugepage": "always [madvise] never",
      "numa_nodes": 1
    },

    "gpu_sysfs_cards": [                       // amdgpu driver view, present even for CPU runs
      { "card": "card1", "vendor_id": "0x1002", "device_id": "0x1900",
        "vram_total_bytes": 1073741824, "vram_used_bytes": 643448832,
        "gtt_total_bytes": 11811160064, "gtt_used_bytes": 0 }
    ]
  },

  "software": {
    "umembench_version": "0.1.0",
    "build_type": "RelWithDebInfo",
    "compiler": "GNU 16.2.1",
    "cxx_flags": "-march=x86-64-v3 -Wall -Wextra -Wpedantic",
    "march": "x86-64-v3",                      // never "native"
    "vulkan_shader_compiler": "/usr/bin/glslc", // "none" when not built with Vulkan
    "have_vulkan": true
  },

  "backend": {
    "requested": "auto",                       // auto | cpu | vulkan
    "selected": "cpu",                         // what actually ran
    "threads": 1,                              // effective, not requested
    "threads_note": "worker threads shard the working set",
    "detail": "always available: host threads + anonymous mmap buffers",
    "probes": [                                // availability of *every* backend, always
      { "backend": "cpu", "available": true, "detail": "always available: ..." },
      { "backend": "vulkan", "available": true,
        "detail": "AMD Radeon 780M Graphics (RADV PHOENIX) (radv Mesa 26.2.6, Vulkan 1.4.354,
                   integrated_gpu); workloads implemented on this backend: stream_read" }
    ]
  },

  "gpu": {
    "api": "vulkan",
    "loader_available": true,
    "device_found": true,
    "reason": "",                              // non-empty when device_found == false
    "device_name": "AMD Radeon 780M Graphics (RADV PHOENIX)",
    "device_type": "integrated_gpu",           // integrated_gpu|discrete_gpu|virtual_gpu|cpu|other
    "driver_name": "radv", "driver_info": "Mesa 26.2.6", "driver_version": "109060102",
    "api_version": "1.4.354",
    "timestamp_supported": true,        // 1.5: device can time a dispatch
    "timestamp_period_ns": 10.019,      // VkPhysicalDeviceLimits::timestampPeriod
    "timestamp_valid_bits": 64,         // compute queue family timestampValidBits
    "selected_index": 0,
    "largest_heap_bytes": 8589934592,
    "device_local_host_visible": true,          // the UMA zero-copy property
    "device_local_host_visible_bytes": 8589934592,  // largest such heap (not a sum)
    "notes": ["memory type 3 is DEVICE_LOCAL|HOST_VISIBLE (heap 1, 8589934592 B)",
              "compute queue family index=0"]
  },

  "workload": {
    "name": "pointer_chase",                   // canonical machine name (underscores)
    "cli_name": "pointer-chase",               // the spelling the CLI accepts
    "pattern": "random",                       // derived from the workload, as executed
    "working_set_bytes": 67108864,
    "working_set_human": "64.00 MiB",
    "stride_bytes": 64,                        // 8 for sequential_* (element stride)
    "elements": 1048576,                       // working_set / stride
    "inner_passes_per_repetition": 8,          // passes over the region per repetition
    "read_accumulators": 4,                    // independent accumulators in read kernels
    "bytes_transferred_per_pass": 0,           // counted bytes per pass (0 = latency workload)
    "bytes_transferred_definition":
      "no throughput is reported: pointer_chase measures dependent-load latency ...",
    "threads": 1,
    "warmup_repetitions": 3,
    "measured_repetitions": 10,
    "buffer_alignment_bytes": 4096,
    "seed": 12345,
    "memory_required_bytes": 67239936,         // data + dst/index + slack
    "memory_budget_bytes": 2147483648,         // --max-size policy cap
    "memory_available_bytes": 9523990528       // MemAvailable when the run started
  },

  "measurements": {
    "raw_csv": "raw.csv",
    "summary_csv": "summary.csv",
    "raw_rows": 111,                           // includes prepare/warmup/finalize rows
    "metrics": [                               // the metric vocabulary of this run
      { "name": "alloc_ms", "unit": "ms" },              // prepare phase
      { "name": "init_ms", "unit": "ms" },               // prepare phase
      { "name": "bytes_allocated", "unit": "B" },        // prepare phase
      { "name": "latency_ns_per_access", "unit": "ns" },
      { "name": "elapsed_ms", "unit": "ms" },
      { "name": "hops", "unit": "count" },
      { "name": "verify_ms", "unit": "ms" },             // finalize phase
      { "name": "verify_ok", "unit": "bool" },           // finalize phase (1 = passed)
      { "name": "verify_elements_checked", "unit": "count" }
    ]
  },

  "kv": {                                    // present only for KV-shaped runs (`uma-bench kv`)
    "op": "gather_blocks",                   // scan|block_scoring|topk_selection|gather_blocks|
                                             //   copy_compact|quant_dequant|metadata_traversal
    "dtype": "fp16",                         // fp32 | fp16 (storage format; see kv_workload_model.md §3)
    "access": "random",
    "geometry": { "tokens": 4096, "layers": 32, "kv_heads": 8, "head_dim": 128,
                  "block_tokens": 16, "blocks": 8192, "blocks_per_layer": 256,
                  "elements": 134217728, "elements_per_block": 16384,
                  "block_bytes": 32768, "pool_bytes": 268435456,
                  "metadata_bytes": 131072 },
    "selection": { "selected_blocks": 410, "selection_ratio": 0.05, "stride_blocks": 4 },
    "traffic": {
      "useful_bytes": 26869760,              // operation-defined (kv_workload_model.md §4)
      "total_traffic_bytes": 26869760,       // includes intermediates (differs for quant_dequant)
      "definition": "useful = total = 2 * k * block_bytes: ..."
    },
    "fp16_conv": "f16c",                       // resolved decode path: f16c | scalar (1.4)
    "validation": { "enabled": true, "result": "match", "reference_ms": 12.4, "verify_ms": 0.9 },
    "selection_prep_ms": 31.2
  },

  "contention": {                            // present only for contention runs (mode != single)
    "mode": "concurrent",                    // cpu_only | gpu_only | concurrent
    "scenario": "seq-cpu__seq-gpu",
    "set_index": 0, "order_index": 1, "streams": 2,
    "synchronisation": { "mechanism": "two shared StartGates ...",
                         "warmup_wait_us": 1096692.0, "measured_skew_us": 240.5 },
    "cpu": { "workload": "sequential-read", "threads": 4, "working_set_bytes": 67108864,
             "stride_bytes": 8, "baseline_experiment_id": "seq-cpu__seq-gpu-cpu_only-set0" },
    "gpu": { "workload": "strided-read", "working_set_bytes": 67108864,
             "stride_bytes": 8, "baseline_experiment_id": "seq-cpu__seq-gpu-gpu_only-set0" },
    "cooldown_ms": 800, "randomized_order": true, "order_seed": 11,
    "clocks_during_measured_window": {       // sampled while the measured window was open
      "samples": 2410,
      "sampler": "cpufreq policy0 scaling_cur_freq + pp_dpm_sclk every ~2 ms",
      "cpu_freq_mean_mhz": 2181.0, "cpu_freq_min_mhz": 1801.0, "cpu_freq_max_mhz": 3301.0,
      "has_gpu_clock_samples": true,
      "gpu_sclk_mean_mhz": 1290.0, "gpu_sclk_min_mhz": 1100.0, "gpu_sclk_max_mhz": 1600.0
    },
    "run_energy_joules": 8.11,               // RAPL package energy over the whole condition
    "thermal_before": { "...": "..." },      // point samples; see §3.3
    "thermal_measured_start": { "...": "..." },
    "thermal_after": { "...": "..." }
  },

  "summary": [
    {
      "backend": "cpu",                      // per-row backend: one file can hold both streams
      "metric": "latency_ns_per_access",
      "unit": "ns",
      "scope": "aggregate",                    // aggregate | thread
      "thread_id": -1,
      "n": 9,
      "mean": 19.693, "median": 16.530, "stdev": 5.928,
      "min": 14.973, "max": 33.670,
      "p05": 15.337, "p95": 28.561, "p99": 32.648,
      "cv": 0.3007,
      "outliers": 1
    }
  ],

  "notes": [
    "buffer=paged anonymous mmap, MADV_HUGEPAGE=advised",
    "no CPU affinity pinning or frequency pinning in this skeleton: ...",
    "warning: latency_chase is a random-order pointer chase; pattern forced to 'random'"
  ]
}
```

### 1.1 `hardware.cpu.caches[]`

| Field | Type | Meaning |
|---|---|---|
| `level` | string | `L1d`, `L1i`, `L2`, `L3` … derived from sysfs `level`+`type` |
| `type` | string | `Data`, `Instruction`, `Unified` |
| `size_bytes` | integer | per instance |
| `coherency_line_bytes` | integer | sysfs `coherency_line_size` |
| `shared_cpu_list` | string | one sysfs mask of the sharing set (e.g. `0-1` for SMT siblings) |
| `instances` | integer | number of distinct sharing sets = number of physical cache instances |

`instances` is what turns "16 MiB L3" into "one 16 MiB shared L3", which is exactly the fact a
UMA contention experiment depends on. Nothing is hard-coded; siblings are discovered.

### 1.2 `gpu`

Filled by a runtime probe, never compiled in. Empty strings / `false` / `0` mean "not observed".
`device_local_host_visible == false` means no Vulkan memory type is simultaneously on-device and
host-mappable, i.e. the zero-copy path does not exist and the Vulkan backend refuses to run.

Note that `gpu.device_local_host_visible_bytes` (Vulkan heap, 8 GiB here) and
`hardware.gpu_sysfs_cards[].gtt_total_bytes` (sysfs, 11 GiB here) are independent measurements and
do not have to agree. Both are recorded; neither is treated as authoritative.

## 2. `raw.csv`

Header, in order:

```csv
experiment_id,timestamp_utc,phase,run_index,thread_id,backend,workload,pattern,working_set_bytes,stride_bytes,threads,metric,value,unit
```

| Column | Type | Semantics |
|---|---|---|
| `experiment_id` | string | matches `experiment.id` |
| `timestamp_utc` | string | run start (identical on every row of the file) |
| `phase` | enum | `prepare` (alloc/init), `warmup`, `measured`, `finalize` (verification) |
| `run_index` | int | 0-based index **within** the phase |
| `thread_id` | int | `-1` = cross-thread aggregate; `>= 0` = worker index |
| `backend` | enum | `cpu` or `vulkan` — **per row**, so a concurrent CPU+GPU experiment has both in one file |
| `workload` | enum | `stream_read`, `stream_write`, `stream_copy`, `latency_chase` |
| `pattern` | enum | `sequential`, `stride`, `random` (as executed) |
| `working_set_bytes` | int | bytes covered by the pattern |
| `stride_bytes` | int | access spacing |
| `threads` | int | effective thread count (1 for GPU) |
| `metric` | string | metric name, e.g. `effective_bandwidth_gbps` |
| `value` | float | `%.17g` — round-trips a double exactly |
| `unit` | string | `GB/s`, `ns`, `ms`, `B`, `count` |

Long format: a repetition with three metrics produces three rows, and a multi-threaded CPU run
produces `1 + threads` rows per repetition per metric.

Metric vocabulary (schema 1.1):

| Metric | Unit | Phase | Backends | Definition |
|---|---|---|---|---|
| `effective_bandwidth_gbps` | GB/s | measured | cpu | counted bytes / elapsed / 1e9 (counted bytes per workload: methodology §2). **Not** DRAM bandwidth. |
| `elapsed_ms` | ms | measured | cpu, vulkan | wall-clock duration of one repetition |
| `bytes_transferred` | B | measured | cpu | counted bytes for that row (aggregate or thread region) |
| `elements` | count | measured | cpu | element visits for that row (× `inner_passes`) |
| `latency_ns_per_access` | ns | measured | cpu | elapsed × 1e9 / hops (dependent loads) |
| `hops` | count | measured | cpu | dependent loads in one repetition |
| `alloc_ms`, `init_ms` | ms | prepare | cpu | allocation and initialization cost, excluded from statistics |
| `bytes_allocated` | B | prepare | cpu | buffer bytes actually mapped |
| `verify_ms` | ms | finalize | cpu | cost of the correctness scan |
| `verify_ok` | bool | finalize | cpu | 1 = the run's self-check passed (a failed check exits 5) |
| `verify_elements_checked` | count | finalize | cpu | elements covered by the correctness check |
| `useful_word_bandwidth_gbps` | GB/s | measured | vulkan | useful words only, over the **e2e** window (see the GPU caveat) |
| `e2e_ms` | ms | measured | vulkan | host clock around `vkQueueSubmit` … fence signal (what a caller waits for) |
| `kernel_ms` | ms | measured | vulkan | device timestamps (`TOP_OF_PIPE`…`BOTTOM_OF_PIPE`), `Δticks × timestampPeriod × 1e-6`. **Absent** when the device exposes no valid timestamps — never fabricated |
| `dispatch_overhead_ms` | ms | measured | vulkan | `e2e_ms − kernel_ms`: submit, queue processing, fence signalling |
| `kernel_bandwidth_gbps` | GB/s | measured | vulkan | useful bytes / `kernel_ms`: device-side rate, excluding submit overhead |
| `transfer_ms` | ms | measured | vulkan | staging copies only; `0.0` on the zero-copy path |
| `useful_bytes` | B | measured | vulkan, cpu (kv) | counted bytes for that lane (GPU: nodes × 4 B; KV: `metadata.kv.traffic.useful_bytes`) |
| `total_traffic_gbps` | GB/s | measured | cpu (kv) | total implementation traffic / elapsed — differs from `effective_bandwidth_gbps` only where an intermediate exists (quantization) |
| `total_traffic_bytes` | B | measured | cpu (kv) | total bytes moved, including intermediates |
| `blocks` | count | measured | cpu (kv) | block visits in one repetition |
| `latency_us_per_selection` | µs | measured | cpu (kv) | one whole top-k selection (the op is latency-bound, not bandwidth-bound) |
| `ties_resolved` | count | measured | cpu (kv) | top-k selections decided by the lower-index tie rule |
| `max_abs_error`, `mean_abs_error`, `mean_block_scale` | element units | measured | cpu (kv) | quantization accuracy |
| `selection_prep_ms`, `reference_ms` | ms | prepare | cpu (kv) | score/selection precomputation and the single-threaded reference run |
| `verify_ms`, `verify_ok` | ms / bool | finalize | cpu (kv) | reference comparison cost and verdict |
| `fold_xor` | count | measured | vulkan | kernel XOR fold; must equal the host reference |

`useful_word_bandwidth_gbps` is deliberately *not* called `bandwidth_gbps`: it counts useful words
only, so it must not be compared across strides or against the CPU streaming metric.

## 3. `summary.csv`

```csv
experiment_id,backend,workload,scope,thread_id,metric,unit,n,mean,median,stdev,min,max,p05,p95,p99,cv,outliers
```

| Column | Semantics |
|---|---|
| `scope` | `aggregate` (`thread_id = -1`) or `thread` |
| `n` | number of measured repetitions backing this row (warm-up excluded) |
| `mean`, `median`, `stdev`, `min`, `max` | standard definitions; `stdev` is the **sample** stdev (`n-1`), `0` when `n < 2` |
| `p05`, `p95`, `p99` | linear-interpolated percentiles |
| `cv` | `stdev / mean`, `0` when `mean == 0` |
| `outliers` | count outside `[Q1 - 1.5·IQR, Q3 + 1.5·IQR]` |

Built from `phase == "measured"` rows only. `prepare`, `warmup` and `finalize` rows are never
summarised: setup cost and verification cost must not contaminate a bandwidth statistic.

`metadata.summary` contains exactly the same rows (with full precision) for consumers that want a
single file.

## 4. Invariants

1. `metadata.json` exists **iff** the run completed. Incomplete runs leave a directory without it.
2. No file with a final name is ever partially written (tmp + rename).
3. Every `summary.csv` row is reproducible from `raw.csv` using only rows with
   `phase == "measured"` — this is enforced by `python -m uma_membench verify` (CTest).
4. Every row's `(experiment_id, working_set_bytes, stride_bytes, threads)` agrees with
   `metadata.workload`.
4b. Exactly one `prepare` group (3 rows) and one `finalize` group (3 rows) exist per run, with
   `thread_id = -1`. A run whose verification failed never writes `metadata.json`.
4c. In a `concurrent` run, rows of both backends are present and each aggregate row
   (`thread_id = -1`) covers the same wall-clock window, because both streams were released by the
   same gate. `contention.synchronisation.measured_skew_us` quantifies the residual. Outliers are
   never removed: `summary.csv` summarises every measured repetition.
5. `thread_id` ranges over `{-1, 0..threads-1}`; the GPU backend only emits `-1`.
6. For each repetition there is exactly one row per metric per thread.
7. Numbers are IEEE doubles in decimal form; `null` (JSON) / empty cell (CSV) is used only for
   non-finite values, which in practice means "not computed".
8. Hardware/software fields may be `""` when the host does not expose them. Absence is data:
   consumers must render it as "unknown", never as zero.

## 5. Versioning

* `schema.version` follows `MAJOR.MINOR`. Adding an optional field, a metric or a metric unit is a
  MINOR change; renaming/removing a field or changing a definition (e.g. what `bandwidth_gbps`
  counts) is MAJOR.
* A MAJOR change requires a row in `docs/roadmap.md` explaining what old results mean.
* Because raw rows are long-format, adding metrics never invalidates old files; new files simply
  contain more rows.
* Consumers should ignore unknown keys, and should select metrics by name rather than by column
  position.

## 6. Consuming the data

Python (stdlib only):

```python
import sys; sys.path.insert(0, "python")
from uma_membench.io import load_all
from uma_membench import stats

for experiment in load_all("results"):
    values = experiment.values("latency_ns_per_access")      # measured + aggregate only
    summary = stats.summarize(values)
    lo, hi = stats.bootstrap_ci(values)
    print(experiment.id, experiment.working_set_bytes, summary["median"], (lo, hi))
```

Shell:

```sh
jq -r '.experiment.id, .workload.working_set_bytes, .backend.selected' results/*/metadata.json
awk -F, 'NR>1 && $3=="measured" && $5==-1 && $12=="latency_ns_per_access" {print $1","$13}' \
    results/*/raw.csv
```

### 5.1 Changes from schema 1.0 → 1.1

Renames (semantics unchanged, names made precise; 1.0 files keep their old names and remain
valid data):

| 1.0 | 1.1 | Why |
|---|---|---|
| `bandwidth_gbps` | `effective_bandwidth_gbps` | the number counts *useful* bytes; it is not DRAM bandwidth |
| `bytes_touched` | `bytes_transferred` | matches the documented per-workload byte definition |
| workload `stream_read` | `strided_read` | stride-based read; `sequential_read` is a different workload |
| workload `latency_chase` | `pointer_chase` | describes the mechanism (dependent loads) |
| phase `warmup`/`measured` | + `prepare`, `finalize` | setup and verification cost are now recorded instead of invisible |

Added fields (additive, ignore-if-unknown): `workload.cli_name`, `.elements`,
`.inner_passes_per_repetition`, `.read_accumulators`, `.bytes_transferred_per_pass`,
`.bytes_transferred_definition`, `.memory_required_bytes`, `.memory_budget_bytes`,
`.memory_available_bytes`, plus the `bytes_transferred`/`elements`/`verify_*` metrics.
`sweep-summary.csv` is a new optional file in the output root (one row per experiment).

### 5.2 Changes from schema 1.1 → 1.2

* `RunRecord` and therefore `raw.csv` / `summary.csv` carry a **per-row** backend. In 1.1 the
  backend was a property of the whole experiment, which cannot represent a concurrent CPU+GPU run.
* New optional `metadata.contention` block (present for every condition of a contention
  experiment, including the baselines, so the whole set is self-describing).
* New GPU metric name `useful_bytes` (was `bytes_touched`).
* `metadata.contention.clocks_during_measured_window` is sampled data, not a summary statistic:
  it exists so a reader can check whether a throughput ratio is explained by a clock change.
* `sweep-summary.csv` merges with an existing file instead of replacing it (several sweeps may
  share an output directory).

### 5.3 Changes from schema 1.2 → 1.3

* New optional `metadata.kv` block for KV-shaped runs (geometry, selection, traffic accounting,
  validation status, preparation timings).
* New metrics: `total_traffic_gbps`, `total_traffic_bytes`, `blocks`, `latency_us_per_selection`,
  `ties_resolved`, `max_abs_error`, `mean_abs_error`, `mean_block_scale`, `reference_ms`,
  `selection_prep_ms`.
* The KV module uses the ordinary columns meaningfully: `workload` is the KV operation,
  `working_set_bytes` is the pool size, `stride_bytes` is the block size, `pattern` is the access
  order, `threads` is the worker count.
* A KV run whose reference comparison fails exits 5 and leaves no `metadata.json`, like any other
  verification failure.

### 5.6 Added in schema 1.6 (M6)

Optional keys inside `metadata.contention`, written when the primary stream of a contention
condition is a KV operation (absent for the M2 CPU-vs-GPU mode, which is unchanged):

| Key | Meaning |
|---|---|
| `primary_stream` | `cpu` / `gpu` / `cpu-kv:<op>` / `gpu-kv:<op>` — which stream the ratios grade |
| `secondary_stream` | the other stream (`gpu` / `cpu`) |
| `kv.op`, `kv.backend`, `kv.profile` | the KV operation, the engine it ran on, and the JSON profile that defined its geometry |
| `kv.tokens`, `kv.pool_bytes`, `kv.selected_blocks`, `kv.selectivity` | the measured geometry |
| `kv.reference_result` | the per-pass reference verdict (`match` / `disabled`); a mismatch aborts the run (exit 5) before this file is written |

`contention.json` moves 1.0 → **1.1** additively: `stream_roles`, `kv_primary`, per-ratio
`roles` (primary/secondary baseline, concurrent and slowdown) and the generic
`clock_accounting.primary_clock_ratio` / `clock_expected_slowdown` /
`unexplained_slowdown`. `contention-ratios.csv` appends 13 columns
(`primary_stream`, `secondary_stream`, `primary_metric`, `secondary_metric`,
`primary_baseline`, `primary_concurrent`, `primary_slowdown`, `secondary_baseline`,
`secondary_concurrent`, `secondary_slowdown`, `primary_clock_ratio`,
`clock_expected_slowdown`, `unexplained_slowdown`); the pre-existing `cpu_*`/`gpu_*` columns
keep their meaning (the stream that ran on that backend), so older readers and older datasets
remain valid.

### 5.4 Added in schema 1.4 (M4)

| Field | Meaning |
|---|---|
| `metadata.cpu_pin` | `{policy, source, requested[], observed[]}` — worker affinity. `source` is `thread_siblings_list` (topology-derived), `compact-order`, or `none`; `observed` holds `sched_getcpu()` from inside each worker after pinning, so requested and actual placement can be compared. Absent in 1.0–1.3 runs (those were unpinned). |
| `metadata.kv.fp16_conv` | resolved FP16 decode path (`f16c` or `scalar`, never `auto`). Both decode bitwise-identically; the F16C `scoring` path accumulates with fused multiply-add, so scores can differ from scalar mode in the last ULPs (bounded by test, see `docs/kv_workload_model.md` §3). |
| `metadata.contention.sets` | how many times the condition set was repeated (needed to reproduce `--sets`). |
| `<out>/kv-sweep-summary.csv` | one row per KV sweep run: `op, backend, tokens, pool_bytes, selectivity, k_blocks, threads, pin, fp16_conv, median_ms, iqr_ms, cv, useful_gbps, total_gbps`. |

`raw.csv` columns are unchanged from 1.2, so older runs remain loadable by every consumer.

### 5.5 Added in schema 1.5 (M5.1)

* GPU raw rows gain `e2e_ms`, `kernel_ms`, `transfer_ms`, `dispatch_overhead_ms` and
  `kernel_bandwidth_gbps`. `elapsed_ms` keeps its meaning (`e2e_ms`, backward compatible).
* `metadata.gpu` gains `timestamp_supported`, `timestamp_period_ns`, `timestamp_valid_bits`.
  When `timestamp_supported` is false the kernel-time metrics are **omitted** (not zero, not NaN)
  and a run note says why, so no consumer can mistake an absent measurement for a fast kernel.
* New GPU-only workload `gpu_empty_dispatch` (`--workload empty-dispatch`): one workgroup, no
  traffic, used to calibrate the minimum dispatch cost.
