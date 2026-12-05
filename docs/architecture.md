# Architecture

This document describes the software architecture of UMA-MemBench M0: modules, interfaces,
data flow, configuration, execution lifecycle, error handling, and the strategies for
reproducibility and testing. It is written so that a new workload or backend can be added without
touching the engine.

Every hardware-related statement is grounded in
[environment_report.md](environment_report.md), which was produced by discovery on the reference
machine (Ryzen 7 250 / Radeon 780M / Fedora 44 / kernel 7.3.3). Where something is assumed rather
than verified, it is listed in [Assumptions](#assumptions) — none of them are silent.

---

## 1. Goals and non-goals

**Goals**

* Characterize a *unified* memory pool from two independent engines (host threads and the
  integrated GPU) using the same workload description, configuration format and result schema.
* Make every number attributable: hardware state, build flags, configuration, raw values.
* Fail loudly and specifically. A benchmark run that cannot prove its conditions must not
  produce a result file.
* Reproducible-by-construction: explicit `-march`, seeded access patterns, recorded environment.
* Portrait of the host: no third-party C++ dependency, CPU-only build always available.

**Non-goals (M0)**

* Peak-performance tuning or comparison with published numbers.
* Distributed/cluster execution, cloud orchestration.
* Modelling of NVMe/PCIe paths (the reference machine is single-package UMA).
* Any GPU runtime that is not verified to work on the target machine (see §7.3).

## 2. Layering

```
                      src/main.cpp                CLI parsing only
                            |
                      src/runner.cpp              lifecycle, backend selection, reporting
                       /            \
        src/serialize.cpp      src/backends/factory.cpp
        (JSON + CSV out)              |
                        +-------------+-------------+
                        |                           |
          backends/cpu_backend.cpp        backends/vulkan_backend.cpp
                        |                           |
                    workload.cpp                workload.cpp
                                \             /
                                  timing.cpp
                                       |
             hardware.cpp (sysfs/proc)   config.cpp   stats.cpp   types.cpp
```

Rules that keep this shape:

* `main.cpp` knows nothing about workloads; `runner.cpp` knows nothing about shaders.
* Backends never touch the filesystem, never read the clock for timestamps, and never print.
  They receive a `RunSpec` and emit `RunRecord`s.
* The engine (`runner`) owns the meaning of "an experiment"; the backend owns the meaning of "a
  measurement".
* `hardware.cpp` depends only on sysfs/proc; it has no Vulkan or threading dependency, so the
  hardware snapshot is identical in CPU-only and GPU builds.

## 3. Modules

| Module | Files | Responsibility |
|---|---|---|
| **CLI** | `src/cli.cpp`, `include/umembench/cli.h` | Subcommand parsing (`cpu`/`gpu`/`run`), flag→config mapping, sweep flags, `--dry-run`. Testable without spawning a process; `main.cpp` only maps exceptions to exit codes. |
| **Core runner** | `src/runner.cpp`, `src/backends/factory.cpp` | Resolve config → validate → discover hardware → enforce memory policy → probe backends → select → run → serialize → report. Owns exit codes and sweeps. |
| **Hardware discovery** | `src/hardware.cpp` | CPU model/topology/caches/ISA, frequency governance, memory, THP, NUMA node count, kernel cmdline/boot id, amdgpu VRAM/GTT partition from sysfs. Never throws on unreadable files. |
| **CPU backend** | `src/backends/cpu_backend.cpp` | Eight workloads plus copy over page-aligned anonymous mappings: sequential/strided/random read+write, read-modify-write, pointer-chase latency; N worker threads shard the working set; aggregate + per-thread rows; per-run content verification; `prepare`/`finalize` rows for setup and verification cost. |
| **GPU backend** | `src/backends/vulkan_backend.cpp`, `shaders/memtouch.comp` | Vulkan compute: instance → physical device → compute queue → `DEVICE_LOCAL\|HOST_VISIBLE` memory → zero-copy fill → verify → timed dispatches. CPU-only builds compile a refusing stub. |
| **Workload generators** | `src/workload.cpp` | Deterministic buffer content, single-Hamiltonian-cycle pointer chains, buffer allocation/HPAGE advice, XOR reference fold for verification. |
| **Timing & measurement** | `src/timing.cpp` | Monotonic `steady_clock` timing, UTC ISO-8601 timestamps. Single deliberate timing source (see §10.2). |
| **Experiment configuration** | `src/config.cpp` | `key = value` parser with explicit validation, size suffixes, alias resolution, warnings for implied settings. |
| **Result serialization** | `src/serialize.cpp` | Streaming JSON writer (no parser dependency), long-format CSV, atomic writes, metadata-last completion contract. |
| **Statistical analysis** | `src/stats.cpp`, `python/uma_membench/stats.py` | mean/median/stdev/min/max/p05/p95/p99/cv/outlier count, twice, in two languages, cross-checked. |
| **Plot generation** | `python/uma_membench/plots.py` | Sweep curves with bootstrap CIs, per-repetition spread, backend comparison. matplotlib imported lazily. |

## 4. Core interfaces and data structures

### 4.1 Configuration (`config.h`)

```cpp
struct Config {
  std::string name, experiment_id, out_dir;
  Backend     backend     = Backend::Auto;      // Auto|Cpu|Vulkan
  Workload    workload    = Workload::StreamCopy;
  Pattern     pattern     = Pattern::Sequential;
  std::uint64_t working_set_bytes = 64ull << 20;
  std::uint64_t stride_bytes      = 64;
  int threads = 0;        // 0 => all allowed CPUs
  int warmup = 3, repetitions = 11;
  std::uint64_t seed = 12345;
  int vulkan_device_index = -1;                 // -1 => auto-select
  bool allow_software_vulkan = false;
  bool force = false;
  std::vector<std::string> warnings;            // filled by validate()
  int effective_threads(int allowed_cpus) const;
};
```

Plus the measurement controls added in M1: `max_size_bytes` (memory budget),
`accumulators` (1 or 4 independent read accumulators — a documented, recorded measurement choice),
and `explicit_keys` (which settings the user actually chose, so implied normalisation never
silently overrides a deliberate value).

`Config` *is* the reproducibility record: every field that can change a measurement is a field
here, and every field here is echoed into `metadata.json`. There is no per-backend side channel,
no environment-variable magic, no hidden default inside a benchmark.

### 4.2 Backend interface (`backend.h`)

```cpp
struct BackendStatus { bool available; std::string detail; };

struct RunSpec {
  const Config* cfg;
  const HardwareSnapshot* hw;
  int threads;                                // already resolved
  std::vector<std::string>* notes;            // backend appends run observations
};

using EmitFn = std::function<void(const RunRecord&)>;

class IBackend {
 public:
  virtual ~IBackend() = default;
  virtual Backend kind() const = 0;
  virtual BackendStatus status() const = 0;   // evaluated on this machine, now
  virtual void run(const RunSpec&, const EmitFn&) = 0;
};

std::unique_ptr<IBackend> make_backend(Backend, const Config&);
GpuProbe probe_gpu(const Config&);
```

Three properties matter:

1. `status()` is a *runtime* question with no assumption baked in; both backends are always
   constructed so that the availability of the backend that was **not** used is still recorded.
2. `run()` emits raw rows through a callback instead of returning a container: the runner decides
   whether to buffer, stream or discard, so a future memory-cap-heavy workload does not have to be
   rewritten.
3. Emission happens on the runner's thread in a deterministic order (aggregate row first, then
   worker rows), so raw.csv is stable and diffable.

### 4.3 Measurement rows (`types.h`)

```cpp
struct Measurement { std::string metric; double value; std::string unit; };

struct RunRecord {
  int   run_index = 0;        // repetition index within its phase
  int   thread_id = -1;       // -1 = cross-thread aggregate
  Phase phase     = Phase::Measured;   // Warmup | Measured
  std::vector<Measurement> metrics;
};
```

Long-form rows (one column pair `metric,value,unit`) were chosen over a wide table so that adding
a metric is not a schema migration, and so `pandas.read_csv(...).pivot_table(...)` or a plain
`dict` both work.

### 4.4 Hardware snapshot (`hardware.h`)

```cpp
struct HardwareSnapshot {
  std::string hostname, machine, os_pretty_name, kernel_release, boot_id, kernel_cmdline,
              allowed_cpus;
  CpuInfo cpu;                       // model, family/model/stepping, cores, caches, governor, EPP,
                                     //   frequency windows, microcode, ISA flags
  MemoryInfo memory;                 // total/available/swap, THP mode, NUMA node count
  std::vector<GpuSysfsCard> gpu_cards;   // amdgpu VRAM carveout / GTT split
};

struct GpuProbe {                    // filled by probe_gpu(), never compiled in
  bool loader_available, device_found, device_local_host_visible;
  std::string reason, device_name, device_type, driver_name, driver_info, driver_version;
  std::uint32_t vendor_id, device_id; int selected_index;
  std::string api_version;
  std::uint64_t heap_count, largest_heap_bytes, device_local_host_visible_bytes;
  std::vector<std::string> notes;
};
```

`GpuProbe` is intentionally separate from `HardwareSnapshot`: sysfs discovery must work in a build
that has no Vulkan at all, and the GPU answer must come from the driver that will actually run the
kernel, not from a sysfs file that merely exists.

### 4.5 Workload primitives (`workload.h`)

```cpp
Buffer allocate_buffer(std::size_t bytes, std::size_t alignment = 4096);  // mmap + MADV_HUGEPAGE
void   free_buffer(Buffer&) noexcept;
void   fill_words(Buffer&, std::uint64_t stride, std::uint64_t seed);     // deterministic content
Chain  build_chain(std::uint64_t working_bytes, std::uint64_t stride, std::uint64_t seed);
void   install_chain(Buffer&, const Chain&, std::uint64_t stride);
std::uint32_t xor_fold(const Buffer&, std::uint64_t stride);              // verification reference
```

`build_chain` builds a permutation with Fisher–Yates and then closes it into a *single cycle*, so
a pointer chase visits every slot exactly once before returning to its start: a genuine
worst-case-dependent-load pattern, not a random walk with revisits.

### 4.6 Statistics (`stats.h`, `stats.py`)

```cpp
struct Summary {
  std::size_t n; double mean, median, stdev, min, max, p05, p95, p99, cv;
  std::size_t outliers;    // outside [Q1-1.5*IQR, Q3+1.5*IQR]
};
```

Both implementations use identical definitions: linear-interpolated percentiles, sample standard
deviation (`n-1`), `cv = 0` when `mean == 0`. The Python side is not a re-implementation for
convenience; it exists so `verify` can catch drift.

## 5. Configuration format

Line-oriented, `key = value`:

```ini
# experiments/cpu_baseline.conf
name = cpu-baseline-stream-copy
backend = cpu
workload = stream_copy
pattern = sequential
working_set = 64MiB
stride = 64B
threads = 8          # 0 = all allowed CPUs
warmup = 3
repetitions = 11
seed = 12345
out = results
```

Precedence: defaults → `--config file` → `--set key=value` / `--key value` / `--key=value`, left to
right. `--dry-run` prints the resolved result, warnings included.

| Key | Type | Default | Notes |
|---|---|---|---|
| `name` | string | `experiment` | free-form label stored in metadata |
| `experiment_id` | string | generated | sanitised to `[A-Za-z0-9._-]` |
| `out` | path | `results` | experiment dir is `<out>/<experiment_id>` |
| `backend` | `auto\|cpu\|vulkan` | `auto` | `auto` resolves to `cpu` (§7.1) |
| `workload` | `sequential_read/write/rmw`, `strided_read/write`, `random_read/write`, `pointer_chase`, `stream_copy` | `strided_read` | dashes and M0 aliases (`stream_read`, `latency_chase`) accepted |
| `pattern` | `sequential\|stride\|random` | `sequential` | `latency_chase` forces `random` |
| `working_set` | size | `256MiB` | binary suffixes `B/K/KiB/M/MiB/G/GiB`; ≥ 4096; multiple of stride |
| `max_size` | size | `2GiB` | per-run memory budget (policy cap, in addition to the 75%-of-available guard) |
| `accumulators` | `1\|4` | `4` | independent accumulators in read kernels; `1` is the add-chain control |
| `stride` | size | `64B` | multiple of 8; must divide `working_set`; **pinned to 8 for `sequential_*`** (a conflicting explicit value is an error) |
| `threads` | int | `0` | `0` = all CPUs allowed by `sched_getaffinity` |
| `warmup` | int | `3` | discarded repetitions, still recorded (`phase=warmup`) |
| `repetitions` | int | `10` | measured; must be ≥ 2 (a stdev needs two samples) |
| `seed` | int | `12345` | seeds buffer content, chain permutation, experiment-id hash |
| `vulkan_device` | int | `-1` | `-1` = auto-select by device type |
| `allow_software_vulkan` | bool | `false` | permit llvmpipe/lavapipe as a *control* |
| `force` | bool | `false` | replace an existing experiment directory |

Why not JSON input? The engine needs a *parser* for input and only a *writer* for output. A
hand-written JSON parser would be the single riskiest component in the measurement path, and a
third-party parser violates the dependency rule. A 30-line line-oriented parser has no such
failure modes, and `metadata.json` — the part machines read — is still real JSON.

Validation is separate from parsing (`validate()`), so bad *values* and bad *combinations* produce
distinct messages: `repetitions=1` is a value error, `working_set` not divisible by `stride` is a
combination error, and an implied setting (`latency_chase` → `pattern=random`) becomes a recorded
warning rather than a silent mutation.

## 6. Execution lifecycle

```
1  parse CLI                   → Config                       [Usage error → exit 1]
2  load config file            → Config (keys validated)      [Config error → exit 2]
3  apply overrides (ordered)
4  validate()                  → normalised Config + warnings [Config error → exit 2]
5  discover_hardware()         → HardwareSnapshot             (never fatal; unknown = "")
6  enforce_memory_policy()     → required ≤ max_size and ≤ 75% available  [Config → exit 2]
7  probe_gpu(cfg)              → GpuProbe                     (absence is data, not an error)
8  construct both backends, record their status()
9  select backend (§7.1)       → IBackend*                    [BackendUnavailable → exit 3]
10 resolve threads             (GPU: 1, recorded with note)
11 generate experiment id
12 create <out>/<id>/          [existing dir without --force → exit 2]
13 backend->run(spec, emit)    → prepare, warm-up, measured, finalize rows
                                                             [Runtime → exit 4,
                                                              Verification → exit 5]
14 summarise measured rows     (prepare/warm-up/finalize rows excluded)
15 write raw.csv → summary.csv → metadata.json (atomic, metadata last)
16 print the summary table, warnings, and artefact paths

A sweep (`--sweep`, `--sweep-preset`) repeats 4–14 once per size with a fresh experiment
directory, then writes `<out>/sweep-summary.csv` and prints a sweep table. Only the primary
metric of each workload is summarised there (`effective_bandwidth_gbps`, or
`latency_ns_per_access` for `pointer_chase`).
```

Notes on the contract:

* The directory is created **before** the run so a failing run leaves evidence (an incomplete
  directory without `metadata.json`) rather than nothing at all.
* `metadata.json` is written last and via `rename()`, so its presence is a *completion marker*:
  consumers (`uma_membench.io.is_complete`) can rely on it.
* A run that fails verification (exit 5) still leaves its directory, but never a completion
  marker.
* Nothing is written to stdout except the human summary; all data goes to files.

## 7. Backend selection and GPU gating

### 7.1 Policy

| Request | Behaviour |
|---|---|
| `auto` | Resolves to `cpu`. The implemented workloads are host-memory bound; the GPU must be chosen deliberately. The resolution is recorded as a note in metadata. |
| `cpu` | Always available. |
| `vulkan` | Probed. If unavailable → exit 3 with the reason. **Never** falls back to CPU. |

`Backend::Auto` deliberately does not "sniff and prefer the GPU": silently switching engines
between machines is exactly the kind of change that makes two result sets incomparable without
anyone noticing.

### 7.2 Two-level gating for Vulkan

```
build time  ─ find_package(Vulkan) AND find_program(glslc)
              ↓ (fails → UMB_HAVE_VULKAN=0: stub backend, CPU-only build still valid)
runtime     ─ vkCreateInstance
              ↓ vkEnumeratePhysicalDevices
            ─ device has a COMPUTE queue family
              ↓ policy: integrated > discrete > virtual; CPU/other only if
                allow_software_vulkan (control runs, never labelled "the GPU")
            ─ memory type with DEVICE_LOCAL|HOST_VISIBLE
              ↓ absent → unavailable: "staged copies are not implemented in this skeleton"
            ─ working_set ≤ that heap
              ↓ else Config error naming both sizes
            ─ host fills the mapped buffer and the GPU must reproduce the host's XOR fold
              ↓ mismatch → Verification error (exit 5)
            ─ timed dispatches
```

The `DEVICE_LOCAL|HOST_VISIBLE` requirement is the UMA property under study: it is the Vulkan
equivalent of the GTT window on this platform. The probe records the heap size it found
(8 GiB per the Vulkan heap list on the reference machine) *and* the sysfs GTT size (11 GiB) — the
two disagree, and both are recorded rather than reconciled by assumption.

### 7.3 Why there is no HIP/OpenCL backend

Per the environment report: ROCm/HIP is not installed and gfx1103 support is unverified; OpenCL
reports zero platforms. Only Vulkan compute is confirmed working. An `IBackend` whose runtime
cannot be executed on the target machine would be untested code shipped as a feature. If a HIP
runtime appears with verified gfx1103 support, it is a new `src/backends/hip_backend.cpp` plus one
enum value and one `case` in `factory.cpp`; nothing in the engine changes.

## 8. Error handling

```cpp
enum class ErrorCode { Usage = 1, Config = 2, BackendUnavailable = 3, Runtime = 4,
                       Verification = 5 };
class Error : public std::runtime_error { ErrorCode code() const noexcept; };
```

* **Exceptions for setup/teardown only.** No code inside a timed region throws, so a measurement
  can never be contaminated by unwinding or by a handler running on another thread.
* **Exit codes are a contract** (documented in `--help`, used by `scripts/sweep.sh` and CI).
* **Worker threads** catch, store the first message under a mutex, and re-throw on the runner
  thread as `Runtime`; a failed worker aborts the repetition loop instead of producing partial
  statistics.
* **Discovery never throws.** Unreadable sysfs (root-only DMI, restricted MSRs) yields an empty
  string/zero, which the schema then shows as absent. Missing information must be visible as
  missing, not silent as zero.
* **Verification failure is its own code.** A GPU/host mismatch is not a "runtime problem"; it
  means the measurement is invalid (`exit 5`), which CI can distinguish from a crash.
* `main()` catches `umb::Error` (prints message + exit code) and any other `std::exception`
  (exit 4), so no user input produces an abort.

## 9. Result serialization

Details live in [result_schema.md](result_schema.md). The architectural decisions:

* **Write-only JSON.** `JsonWriter` is ~120 lines: indentation, escaping, `NaN/Inf → null`,
  comma handling. No parser dependency on the C++ side; Python owns reading.
* **Long-format CSV** for raw rows and for the summary table, so both are trivially loadable.
* **Atomic writes**: each file to `<name>.tmp` then `rename()`. A crash leaves either the previous
  file (none, on first write) or nothing — never a truncated artefact under the final name.
* **Ordering**: `raw.csv`, `summary.csv`, then `metadata.json`.
* **Full float precision** (`%.17g`) so a double round-trips exactly; rounding happens in the
  analysis layer, where it can be justified per figure.

## 10. Reproducibility strategy

### 10.1 What is pinned in the artefact

| Source of variation | How it is handled |
|---|---|
| Code generation | `-march` is an explicit cache variable, `native` is a **fatal error**, and the value is stored in `software.march` |
| Compiler/toolchain | `software.compiler`, `cxx_flags`, `build_type`, `umembench_version`, `vulkan_shader_compiler` |
| Access pattern | `seed` in metadata; buffer content, chain permutation and GPU fold are all derived from it |
| Measurement protocol | `warmup_repetitions`, `measured_repetitions`, `stride_bytes`, `working_set_bytes`, `threads` |
| Machine state | governor, EPP, boost, frequency windows, microcode, THP mode, kernel cmdline, boot id |
| GPU | device name, driver name/info/version, Vulkan API version, heap sizes, memory type(s) usable |
| Missing data | recorded as empty/zero, never invented (DMI/DIMM speed is root-only here) |

### 10.2 What is deliberately *not* pinned (and why)

* **CPU frequency / affinity / THP**: pinning requires privileges that are not available on the
  reference machine (`perf_event_paranoid=2`, `dmesg_restrict=1`, 8 MiB `memlock`, no
  passwordless sudo). Instead the *state* is recorded and the *variance* is reported: `cv`,
  percentiles and per-thread rows. Hiding variance by pinning would overstate generality.
* **Cycle counters**: `rdtsc` needs per-machine calibration and `rdpmc` is restricted here. A
  single monotonic wall clock is honest; a synthetic cycle counter would not be.
* **GPU timestamps**: `vkCmdWriteTimestamp` is available but its behaviour under DVFS needs a
  separate validation study; wall-clock around submit+fence is recorded, and the overhead is
  documented rather than subtracted by a guessed constant.

### 10.3 Double implementation of statistics

`summary.csv` is produced in C++, then independently recomputed in Python from `raw.csv`
(`python -m uma_membench verify`). A schema drift or a subtle formula change fails the check. The
comparison tolerance is `1e-9` relative, so a change of *definition* is caught, not just a change
of formatting.

### 10.4 Experiment identity

`<UTC timestamp>-<workload>-<size>-<stride>-<hash6>`: sortable, human-triageable, and the hash
covers workload, pattern, working set, stride, threads, warmup, repetitions, seed, backend, CPU
model and kernel. Two results with the same id therefore describe the same configuration.

## 11. Testing strategy

Four layers, all runnable offline with `ctest` + `unittest`:

1. **Unit tests (`tests/test_*.cpp`)** — pure functions and invariants: size parsing with suffixes,
   key validation and error text, config-file line numbers, `validate()` rules, percentile/stdev/
   cv definitions, JSON escaping and bracket balance, buffer alignment and determinism,
   chain-is-a-single-cycle, installed-chain-walks-every-slot.
2. **Integration/smoke (`tests/test_runner_smoke.cpp`)** — a real 1 MiB experiment through the
   full runner: asserts the three artefacts exist, that *every required field* is present in
   `metadata.json`, that raw.csv has exactly `(warmup+reps) × (1+threads) × metrics + 1` lines,
   that warm-up rows are excluded from `summary.csv`, that a re-run without `--force` fails with
   `Config`, and that a GPU run either succeeds *as the GPU backend* or fails with an error —
   i.e. never silently becomes a CPU result.
3. **Verification-in-the-run** — the GPU kernel's XOR fold is compared against the host-computed
   reference fold on every run (`exit 5` on mismatch). A backend that stops touching the data
   cannot produce a passing run.
4. **Analysis tests (`python/tests/test_analysis.py`)** — hand-derived expected values for
   percentile/stdev/summary, seed-deterministic bootstrap, incomplete-directory skipping, and the
   measured-aggregate filtering rule.

Not yet covered (roadmap): CI matrix across machines, statistical property tests for the
bootstrap, fuzzing the config parser, and a golden-file test pinning the schema byte-for-byte.

## 12. Extension points

**Add a workload**

1. `enum class Workload` + `to_string` + `parse_workload` in `types.h` / `types.cpp`.
2. A generation primitive if needed in `workload.cpp`.
3. One `case` in the CPU backend (and/or a shader + one branch in the GPU backend).
4. Its metrics (name + unit) in the workload's metrics helper.
5. Documentation: methodology entry, and the metric list in `result_schema.md`.

No engine, serializer or analysis change is required — long-format rows make new metrics
schema-compatible by construction.

**Add a backend**

1. `src/backends/<name>_backend.cpp` implementing `IBackend` (probe in `status()`, run in `run()`).
2. One `enum class Backend` value, one `case` in `factory.cpp`, one line in `runner.cpp`'s probe
   list (so its availability is recorded even when unused).
3. Declare which workloads it implements and refuse the rest, as the Vulkan backend does.

**Add a metric** — emit one more `Measurement` from an existing backend. CSV and JSON handle it;
`summary.csv` and `metadata.summary` gain a group automatically.

## 13. Assumptions

Each of these is a decision that could be wrong; they are listed so they can be challenged.

1. **`Hosts share one memory pool`** — true on the reference machine (single package, single NUMA
   node, iGPU). The design does not assume it: a discrete GPU would simply make the "unified"
   property false, and `GpuProbe.device_type` would say `discrete_gpu`.
2. **Page-aligned anonymous mappings are a fair proxy for application memory.** No `mlock`, no
   NUMA policy, no `MAP_HUGETLB`. THP mode is recorded (`madvise` on this machine) and the
   backend only *advises* huge pages; it never assumes they were granted.
3. **`stride` is a multiple of 8 and divides the working set.** Enforced by `validate()`; not
   silently rounded.
4. **Useful-byte accounting for streaming**: read/write count one traversal, copy counts
   read+write. The GPU reports useful words only (documented, and metric names say so).
5. **The chain's dependent loads are the latency bottleneck** — true for `stride ≥ 8 B` with
   cache-line-sized spacing; the generator guarantees one visit per slot.
6. **Wall-clock timing is adequate for M0** because repetitions are long enough (≥ ms) to dominate
   timer overhead (~25 ns) — and the elapsed value is reported alongside any derived rate, so the
   reader can judge.
7. **`DEVICE_LOCAL|HOST_VISIBLE` is the right Vulkan proxy for UMA zero-copy.** It is a property
   of the memory type actually used for the buffer, checked at runtime.
8. **`auto` should mean CPU.** Debatable; the resolution is recorded in metadata so the choice is
   auditable, and `--set backend=vulkan` overrides it.
9. **Vulkan heap sizes and amdgpu sysfs sizes may disagree** (8 GiB vs 11 GiB GTT here). Both are
   recorded; neither is preferred.
10. **Single-process, single-backend runs.** Concurrency between engines is a research question
    the current engine cannot express yet (roadmap).

## 14. Known gaps in M0

Tracked with priorities in [roadmap.md](roadmap.md). In short: one GPU workload, wall-clock-only
timing, no CPU/GPU contention mode, no cache-line-granular GPU accounting, no memory-bandwidth
(perf) counters, no licence file, no CI matrix, no incremental (crash-safe) raw writes.
