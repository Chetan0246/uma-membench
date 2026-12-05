# KV workload model

Memory-behaviour model for KV-cache shaped operations. It exists to answer *"what does this
operation cost in bytes and time, and which engine should run it?"* for UMA-KVScope — not to
implement inference, and not to reproduce a real model's measured behaviour.

> **Scope statement.** Every buffer is synthetic and deterministically generated from a seed. The
> geometry can be set to a real model's shape, but no result here is a claim about that model's
> actual KV-cache behaviour: real caches hold values with structure (heads, layers, positions) and
> follow access patterns driven by attention, which this module does not model. See §10.

---

## 1. What this module measures

Per operation, on one contiguous KV pool:

* **useful bytes** — the bytes the operation logically reads and writes;
* **total traffic** — the bytes this implementation actually moves (which is larger whenever
  there are intermediates, e.g. the quantized buffer);
* **elapsed time per repetition**, with allocation, initialisation, the single-threaded
  reference run and verification reported **in separate phases**;
* op-specific quantities: selection latency and tie count (top-k), absolute error (quantization),
  blocks visited (metadata).

Both byte counts are recorded side by side in `metadata.kv.traffic`, and every metric row in
`raw.csv` carries `useful_bytes` and `total_traffic_bytes` with the operation's definition string,
so a result explains itself.

## 2. Tensor and memory layout

```
pool:      [layer][block_in_layer][token_in_block][kv_head][head_dim]   (row-major, little-endian)
metadata:  [block]          16 B per block:  score:f32  token_count:u16  flags:u16 reserved:u32
scores:    [block]          f32, written by block scoring, read by top-k
order:     [block]          u32 access order (sequential / strided / seeded permutation)
selection: [k]              u32 selected block ids, ranked
```

with

```
blocks_per_layer = ceil(tokens / block_tokens)          (per layer; last block may be partial)
block            = layer * blocks_per_layer + block_in_layer        (global block id)
elements_per_block = block_tokens * kv_heads * head_dim
block_bytes        = elements_per_block * element_bytes
pool_bytes         = layers * blocks_per_layer * block_bytes
metadata_bytes     = blocks * 16
```

Consequences that matter when reading a result:

* **Blocks are fixed-size.** The last block of a layer may hold fewer than `block_tokens` tokens
  (`metadata.token_count` says how many). Its padding is allocated but never used by a reader that
  respects `token_count` — so `pool_bytes` is slightly larger than the "live" KV bytes for
  token counts that are not multiples of the block size.
* **Metadata lives in its own region**, so `metadata_traversal` traffic is separable from KV data
  traffic instead of being hidden inside it.
* **One allocation per region** (page-aligned `mmap`), so "the working set" is a single measurable
  block of address space and the budget check is exact.

## 3. Storage formats

| Format | Status | Bytes/element | Arithmetic |
|---|---|---|---|
| `fp32` | supported | 4 | native float32 |
| `fp16` | supported | 2 | **IEEE binary16 storage, float32 arithmetic** |
| `bf16`, `fp8`, `int8` storage | **not supported** (rejected with a message naming the supported set) | — | — |

`fp16` is deliberately a *storage* format: values are stored as binary16 and converted to float
for arithmetic. Two decode paths exist, selected by `--fp16-conv auto|f16c|scalar` and recorded as
`metadata.kv.fp16_conv`:

| mode | decode | accumulation in `scoring` |
|---|---|---|
| `f16c` | `_mm256_cvtph_ps`, eight values per instruction (requires `__F16C__`+`__AVX2__`, e.g. `-march=x86-64-v3`) | 8-wide fused multiply-add |
| `scalar` | `half_to_float` per element — the reference decoder used by validation | four independent scalar lanes |
| `auto` | `f16c` when compiled in, else `scalar` | — |

Both decoders are exact for every binary16 value, so the **decoded floats are bitwise identical**
(asserted exhaustively over all finite patterns in `tests/test_kv_ops.cpp`). The F16C `scoring`
path rounds once per fused multiply-add instead of twice, so its scores can differ from scalar mode
in the last ULPs; the deviation is bounded (< 1e-5 relative) by test, and a run is always validated
against the reference *in its own mode*. The software `float_to_half` is used for storing and
implements round-to-nearest-even explicitly, so on-disk content does not depend on the FPU rounding
mode.

This distinction is measurable, not cosmetic: on the reference machine a conversion-bound kernel
runs at ~5.5 GB/s on fp16 storage versus ~22 GB/s on fp32 storage at identical element counts (§9).

`int8` appears only as the **intermediate** of `quant_dequant`, never as a storage format for the
pool.

## 4. Operations and their traffic

`B` = blocks, `K` = selected blocks, `N` = `K * elements_per_block`, `eb` = element bytes.

| Operation | What it does | Useful bytes | Total traffic | Validation |
|---|---|---|---|---|
| `full_block_scan` | reads every element once, order-independent fold over raw element bit patterns | `pool_bytes` | = useful | fold compared bitwise with the reference |
| `block_scoring` | reads every element once, writes one f32 score per block (sum of squares) | `pool_bytes + B*4` | = useful | score array compared bitwise |
| `topk_selection` | reads all scores, writes the ranked selection | `B*4 + K*4` | = useful | index array compared element-wise, including tie order |
| `gather_blocks` | copies the K selected blocks into a contiguous destination | `2*K*block_bytes` | = useful | destination compared with `memcmp` |
| `copy_compact` | gather **plus** a rewritten block table (metadata for the compacted layout) | `2*K*block_bytes + 2*K*16` | = useful | destination **and** compacted metadata compared |
| `quant_dequant` | per-block symmetric int8 quantization followed by dequantization into f32 | `N*eb + N*4` | `useful + 2*N` (int8 written then read) | int8 intermediate, f32 output and max error compared |
| `metadata_traversal` | walks the metadata array only, counting selected blocks | `B*16` | = useful | fold + visited/selected counts compared |

Reads and writes are each counted once; `gather`/`compact` therefore count 2 bytes per element
(read + write). `quant_dequant` is the only operation where **useful ≠ total**, and the gap is
exactly the int8 intermediate.

## 5. Useful bytes versus total memory traffic

* *Useful* is what the operation must logically move to do its job.
* *Total* is what this implementation moves, including intermediates and metadata.
* Neither is DRAM traffic. The pool is walked once per pass and the hardware may fetch whole lines,
  but no counter is available here to measure actual DRAM bytes (see `docs/contention_methodology.md`
  §6 for the same constraint), so **no DRAM-bandwidth claim is made anywhere**.

`effective_bandwidth_gbps` is therefore always `useful_bytes / elapsed`, and
`total_traffic_gbps` is `total_bytes / elapsed`. For every operation except quantization they are
identical by construction, and the result says so rather than implying otherwise.

## 6. Timing phases

| Phase | Contents | Reported as |
|---|---|---|
| `prepare` | allocation (`alloc_ms`), synthetic fill + metadata + access order + score/selection precomputation (`init_ms`, `selection_prep_ms`), and the single-threaded reference run (`reference_ms`) | separate rows, excluded from statistics |
| `warmup` | discarded repetitions | rows with `phase=warmup` |
| `measured` | the operation under test | statistics computed from these rows only |
| `finalize` | comparison with the reference (`verify_ms`, `verify_ok`) | separate row |

Computation is therefore never mixed with allocation or initialisation, and the reference cost is
visible rather than hidden inside the measurement.

## 7. Parameters and profiles

| Parameter | CLI flag | JSON key | Default |
|---|---|---|---|
| operation | `--op` | `workload.op` | `scan` |
| tokens per layer | `--tokens` | `geometry.tokens` | 4096 |
| layers | `--layers` | `geometry.layers` | 32 |
| KV heads | `--kv-heads` | `geometry.kv_heads` | 8 |
| head dimension | `--head-dim` | `geometry.head_dim` | 128 |
| storage type | `--dtype` | `geometry.dtype` | `fp16` |
| block size (tokens) | `--block-tokens` | `geometry.block_tokens` | 16 |
| selected blocks | `--selected-blocks` | `workload.selected_blocks` | 0 (= from ratio) |
| selection ratio | `--selection-ratio` | `workload.selection_ratio` | 0.05 |
| access pattern | `--access` | `workload.access` | sequential |
| strided step | `--stride-blocks` | `workload.stride_blocks` | 1 |
| threads | `--threads` | `run.threads` | 0 (= all CPUs) |
| warm-up / repetitions | `--warmup` / `--repetitions` | `run.warmup` / `run.repetitions` | 3 / 10 |
| seed | `--seed` | `run.seed` | 12345 |
| memory budget | `--max-size` | `run.max_size` | 2 GiB |
| reference validation | `--no-validate` | `run.validate` | on |

Checked-in profiles live in `experiments/kv_profiles/`:

| Profile | Geometry | Purpose |
|---|---|---|
| `kv_tiny_test.json` | 512 tokens, 2 layers, 2 heads, 64 dim, fp16 | tests and quick checks |
| `llama3_8b_4k.json` | 4096 tokens, 32 layers, 8 KV heads (GQA), 128 dim, fp16 | 256 MiB pool; typical decode-time KV cache |
| `mistral_7b_32k.json` | 32768 tokens, same shape | 2 GiB pool, sparse 2 % selection (`max_size` raised deliberately) |
| `llama2_7b_4k_mha.json` | 4096 tokens, 32 KV heads (MHA) | 1 GiB pool; 4× the bytes of the GQA profile |

A profile is geometry plus workload plus run settings:

```jsonc
{
  "name": "llama3-8b-4k",
  "geometry": {"tokens": 4096, "layers": 32, "kv_heads": 8, "head_dim": 128,
               "dtype": "fp16", "block_tokens": 16},
  "workload": {"op": "scan", "access": "sequential", "stride_blocks": 1,
               "selection_ratio": 0.05, "selected_blocks": 0},
  "run": {"threads": 8, "warmup": 3, "repetitions": 10, "seed": 12345,
          "max_size": "2GiB", "validate": true}
}
```

`--print-profile` emits this schema back from a resolved command line, so a profile and a flag set
are interchangeable.

## 8. Determinism, validation and top-k rules

Validation is structural, not statistical. Every run executes a naive single-threaded reference on
the same buffers and compares:

* scan / metadata: the XOR fold and the visited/selected counts;
* scoring: the whole score array, bitwise;
* top-k: the index array, element-wise (order included);
* gather / compaction: destination bytes and compacted metadata with `memcmp`;
* quantization: the int8 intermediate, the f32 output and the maximum error.

A mismatch exits with code 5 and the experiment directory has **no** `metadata.json`, so a failed
validation cannot be mistaken for a result. Validation is on by default; `--no-validate` is recorded
as `validation.result = "disabled"` in metadata, and the console says so.

Determinism (required for the comparison to mean anything):

* order-independent reductions use an **XOR fold over element bit patterns**, never a floating
  point sum whose order depends on scheduling;
* per-block reductions (scoring, quantization) are **serial within a block**, and a block is owned
  by exactly one worker;
* therefore results are identical for 1 thread and for 8 threads — asserted by
  `tests/test_kv_ops.cpp::results_do_not_depend_on_the_thread_count`;
* on-disk content is generated from the seed only, and FP16 storage uses explicit
  round-to-nearest-even.

Top-k rules:

1. higher score wins;
2. equal scores → **lower block index wins**;
3. `k = 0` → empty; `k ≥ blocks` → all blocks in rank order;
4. **NaN scores are rejected** (`Config` error) because ordering NaN is undefined and the result
   would not be verifiable;
5. the number of selections decided by rule 2 is reported as `ties_resolved`.

Edge cases covered by tests: ties at the cut line, all scores equal, negative scores, k=0, k=1,
k=blocks, k>blocks, NaN rejection, and a corrupted-buffer negative test for every output-bearing
operation.

## 9. Reference observations (saved sample)

`llama3_8b_4k.json` geometry (256 MiB pool, 8192 blocks × 32 KiB), fp16 storage, 8 threads unless
noted, 3 warm-up + 10 measured repetitions. Full data: `samples/kv/` (`kv-summary.csv`, plots).

| Operation | useful traffic | total traffic | median GB/s (useful) | cv | ms |
|---|---|---|---|---|---|
| `full_block_scan` | 256.00 MiB | 256.00 MiB | **23.0** | 0.06 | 11.7 |
| `block_scoring` | 256.03 MiB | 256.03 MiB | 5.75 | 0.03 | 46.7 |
| `topk_selection` | 0.03 MiB | 0.03 MiB | — (2.22 ms per selection) | 0.08 | 2.22 |
| `gather_blocks` (5 %) | 25.62 MiB | 25.62 MiB | **31.6** | 0.08 | 0.85 |
| `copy_compact` (5 %) | 25.64 MiB | 25.64 MiB | 30.2 | 0.13 | 0.89 |
| `quant_dequant` (5 %) | 38.44 MiB | 51.25 MiB | 5.62 | 0.12 | 7.18 |
| `metadata_traversal` | 0.12 MiB | 0.12 MiB | 6.0 | 0.50 | 0.02 |

Access-pattern and dtype effects (same geometry, 8 threads):

| Variant | median GB/s |
|---|---|
| scan, sequential | 22.8 |
| scan, strided (4) | 18.0 |
| scan, random | 17.3 |
| scan, fp32 storage (512 MiB pool) | 17.6 |
| scan, 1 / 2 / 4 / 8 threads | 17.0 / 17.2 / 19.3 / 18.6 |

Interpretation, with the caveats that matter:

* **Scan and gather are memory-bound** (23–32 GB/s useful). Gathering 5 % of the pool reaches
  ~31 GB/s because the destination is small and contiguous.
* **`block_scoring` on fp16 storage**: the scalar decode path measures **5.6 GB/s** (it is the
  reference decoder, ~1 element/cycle), while the 8-wide F16C path reaches **23.6 GB/s** — the same
  ballpark as fp32 storage (22.2 GB/s). Both are recorded; which one a run used is in
  `metadata.kv.fp16_conv`. Quote the mode with the number.
* **`topk_selection` is a latency operation**: 2.2 ms over 8192 blocks (~270 ns/block), touching
  0.03 MiB. It is not comparable on a GB/s axis, which is why the plot has a separate panel.
* **`metadata_traversal` is metadata-bound**: 0.12 MiB in ~22 µs, and `cv = 0.50` shows how little
  there is to average. Useful as a lower bound on metadata overhead, not as a bandwidth figure.
* **Quantization** moves 51.25 MiB total for 38.44 MiB useful — the difference is the int8
  intermediate, which is exactly what the metric pair is for. Max absolute error 0.0039 with
  mean 0.0020 at a mean block scale of 0.0079, i.e. within the half-scale rounding bound.

## 10. What this module does *not* establish

1. **No real-model reproduction.** Synthetic values are uniform in [-1, 1); real KV caches have
   structure and outliers that change quantization error and cache behaviour. The profiles match
   *shapes*, nothing else.
2. **No attention.** There is no query, softmax, or accumulation; "scoring" is a sum of squares, a
   stand-in for a relevance score, not a model of attention scores.
3. **No DRAM traffic or stall attribution.** No PMU counters are available unprivileged, so nothing
   here says how much DRAM traffic an operation causes versus L3.
4. **No placement conclusion.** The module produces numbers that UMA-KVScope can use to argue about
   CPU / GPU / near-memory placement; it does not decide placement, and the current GPU-side
   absence of a KV kernel means a CPU-vs-GPU KV comparison is not yet a measurement.
5. **Single machine, single kernel version.** Everything is bounded by `metadata.hardware`.

## 11. Limitations and roadmap

* Line/frame and token padding are allocated; a partial last block inflates `pool_bytes` slightly.
* `scalar` mode is the reference decoder and is conversion-bound by design; use `--fp16-conv f16c`
  for a memory-bound measurement and quote the mode.
* Top-k is a full `partial_sort` over block scores — adequate for thousands of blocks, not tuned
  for millions.
* Gather/compaction copy whole blocks; no scatter/gather of individual tokens.
* No GPU KV kernel yet (roadmap M2.2/M4.6), so the module is CPU-only today.

## 12. Reproduction

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo && ninja -C build

# one operation from a profile
./build/uma-bench kv --profile experiments/kv_profiles/llama3_8b_4k.json \
    --op gather --threads 8 --repetitions 10 --out results/kv

# the saved matrix (7 operations + access patterns + dtype + thread scaling)
./scripts/kv_matrix.sh ./build/uma-bench samples/kv

# analysis
PYTHONPATH=python python3 -m uma_membench kv-summary samples/kv
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind ops --out samples/kv/ops.png
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind patterns --out patterns.png
PYTHONPATH=python python3 -m uma_membench kv-plot samples/kv --kind threads --out threads.png

# a profile round-trip (resolved command line back to JSON)
./build/uma-bench kv --op quant --tokens 2048 --print-profile
```

Sweeps (M4.4): `--sweep-tokens`, `--sweep-selectivity` and the single-run `--selectivity`
(`k = max(1, round(selectivity × blocks))`; mutually exclusive with `--selected-blocks`) write
`<out>/kv-sweep-summary.csv` with one row per executed combination. Combinations that exceed the
memory budget are **skipped with a message**, never silently shrunk. `--pin none|physical|compact`
and `--fp16-conv auto|f16c|scalar` apply to single runs and sweeps alike and are recorded per run.

CLI exit codes are the project-wide ones: `0` ok, `1` usage, `2` config, `4` runtime,
`5` validation failure.
