// CPU memory benchmark engine.
//
// Everything here is host-only: page-aligned anonymous mappings, std::thread
// workers, steady_clock timing, C++20 barrier for repetition start alignment.
//
// Measurement protocol per repetition:
//   * `inner_passes` passes over the thread's region (so a repetition is long
//     enough that the timer, ~25 ns per read pair, is not the measurement);
//   * allocation, initialization and verification are timed separately and
//     emitted as `prepare` / `finalize` rows, never mixed into `measured` rows.
//
// Correctness is checked on every run, before any number is reported:
//   * read workloads: sum of the per-thread accumulators must equal
//     sum_fold64(buffer) * inner_passes (detects mis-indexing, missed slots,
//     or a loop the compiler removed);
//   * write workloads: a full post-run scan must find the last written value in
//     every slot;
//   * read-modify-write: every slot must equal pattern + passes * kRmwIncrement;
//   * stream_copy: every destination element must equal its source element;
//   * pointer_chase: each chain must be a single Hamiltonian cycle.

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "umembench/affinity.h"
#include "umembench/backend.h"
#include "umembench/config.h"
#include "umembench/error.h"
#include "umembench/timing.h"
#include "umembench/workload.h"
#include "../parallel_reps.h"

namespace umb {
namespace {

/// Optimization sink: the shared harness owns the atomic accumulator (a volatile
/// read-modify-write from several workers was a data race).
inline void sink(std::uint64_t v) { parallel::sink(v); }

/// Element visits per repetition. This is a precision knob, not a speed knob:
/// 1e6 elements is only ~80 us for an L1-resident stream, and on this platform
/// repetitions that short are DVFS-dominated (measured: the same 32 KiB
/// sequential-read experiment produced medians of 38 and 84 GB/s across runs at
/// cv ~= 0.4). 8e6 elements keeps a cache-resident repetition around a millisecond,
/// where cv drops and the median is reproducible. DRAM-sized working sets are
/// unaffected because they already exceed the target in a single pass.
constexpr std::uint64_t kMinElementsPerRepetition = 8'000'000;

/// Dependent-load hops per repetition for the pointer chase.
constexpr std::uint64_t kChaseHopsTarget = 1'000'000;

struct Region {
  std::uint64_t offset = 0;      // byte offset into the buffer
  std::uint64_t bytes = 0;       // region length, a multiple of stride
  std::uint64_t first_slot = 0;  // offset / stride
  std::uint64_t elements = 0;    // bytes / stride
};

/// Splits a buffer into `threads` contiguous, stride-aligned regions.
Region partition(const Buffer& buf, int threads, int index, std::uint64_t stride) {
  const std::uint64_t per_thread = buf.bytes / static_cast<std::uint64_t>(threads);
  const std::uint64_t chunk = (per_thread / stride) * stride;  // stride-aligned
  if (chunk < stride) {
    throw Error(ErrorCode::Config,
                "working_set " + human_bytes(buf.bytes) + " is too small for " +
                    std::to_string(threads) + " threads with stride " + std::to_string(stride) +
                    " B (each thread needs at least one element)");
  }
  Region r;
  r.offset = chunk * static_cast<std::uint64_t>(index);
  r.bytes = (index == threads - 1) ? (buf.bytes - r.offset) : chunk;
  r.first_slot = r.offset / stride;
  r.elements = r.bytes / stride;
  return r;
}

// --- kernels ---------------------------------------------------------------
// Every element is visited exactly once per pass. `order == nullptr` means linear
// order; otherwise `order[j]` selects the slot within the region.

/// Read kernels.
///
/// Why there is more than one shape here: with a single accumulator the reduction is
/// a serial add chain, so the loop measures add throughput (1 load/cycle) instead of
/// memory. On this machine that plateau is ~24 GB/s *for every working set*, including
/// 32 KiB which is L1-resident — a flat line, not a memory characterization.
/// Four independent accumulators let the core keep several loads in flight, so the
/// loop responds to cache residency. The choice is a recorded config value
/// (--accumulators 1|4) and every variant is checked by the read verification.
///
/// `__restrict` and the explicitly named accumulators matter: an indexed local array
/// spills to the stack at -O2 and costs ~2 extra memory ops per element (measured
/// 2.5x slower than the single-accumulator version before this was restructured).

template <typename IndexFn>
std::uint64_t sum_serial(const std::uint64_t* __restrict p, std::uint64_t n, IndexFn index) {
  std::uint64_t a0 = 0;
  for (std::uint64_t i = 0; i < n; ++i) a0 += p[index(i)];
  return a0;
}

template <typename IndexFn>
std::uint64_t sum_4way(const std::uint64_t* __restrict p, std::uint64_t n, IndexFn index) {
  std::uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  std::uint64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    a0 += p[index(i)];
    a1 += p[index(i + 1)];
    a2 += p[index(i + 2)];
    a3 += p[index(i + 3)];
  }
  for (; i < n; ++i) a0 += p[index(i)];
  return (a0 + a1) + (a2 + a3);
}

std::uint64_t read_region(const Buffer& buf, const Region& r, std::uint64_t stride_words,
                          const std::uint32_t* order, int accumulators) {
  const auto* base = reinterpret_cast<const std::uint64_t*>(buf.data + r.offset);
  const std::uint64_t n = r.elements;

  if (order != nullptr) {
    const auto index = [order, stride_words](std::uint64_t j) {
      return static_cast<std::uint64_t>(order[j]) * stride_words;
    };
    return (accumulators == 1) ? sum_serial(base, n, index) : sum_4way(base, n, index);
  }
  if (stride_words == 1) {
    // Unit stride: expressed so the compiler can also use vector loads.
    const auto index = [](std::uint64_t i) { return i; };
    return (accumulators == 1) ? sum_serial(base, n, index) : sum_4way(base, n, index);
  }
  const auto index = [stride_words](std::uint64_t i) { return i * stride_words; };
  return (accumulators == 1) ? sum_serial(base, n, index) : sum_4way(base, n, index);
}

void write_region(Buffer& buf, const Region& r, std::uint64_t stride_words,
                  const std::uint32_t* order, std::uint64_t value) {
  auto* base = reinterpret_cast<std::uint64_t*>(buf.data + r.offset);
  if (order != nullptr) {
    for (std::uint64_t j = 0; j < r.elements; ++j) {
      base[static_cast<std::uint64_t>(order[j]) * stride_words] = value;
    }
  } else if (stride_words == 1) {
    for (std::uint64_t i = 0; i < r.elements; ++i) base[i] = value;  // vectorizable
  } else {
    for (std::uint64_t i = 0; i < r.elements; ++i) base[i * stride_words] = value;
  }
  sink(base[0]);  // keeps the store observable even for a one-element region
}

void rmw_region(Buffer& buf, const Region& r) {
  // Element-stride by definition (validate() pins stride to 8 bytes).
  auto* base = reinterpret_cast<std::uint64_t*>(buf.data + r.offset);
  for (std::uint64_t i = 0; i < r.elements; ++i) {
    base[i] += kRmwIncrement;
  }
  sink(base[0]);
}

void copy_region(const Buffer& src, Buffer& dst, const Region& r, std::uint64_t stride_words) {
  const auto* s = reinterpret_cast<const std::uint64_t*>(src.data + r.offset);
  auto* d = reinterpret_cast<std::uint64_t*>(dst.data + r.offset);
  if (stride_words == 1) {
    for (std::uint64_t i = 0; i < r.elements; ++i) d[i] = s[i];  // vectorizable
  } else {
    for (std::uint64_t i = 0; i < r.elements; ++i) d[i * stride_words] = s[i * stride_words];
  }
  sink(d[0]);
}

std::uint64_t chase_region(const Buffer& buf, const Region& r, std::uint64_t hops) {
  const std::byte* base = buf.data + r.offset;
  std::uint64_t node = 0;  // byte offset within the region
  for (std::uint64_t h = 0; h < hops; ++h) {
    std::uint64_t next = 0;
    std::memcpy(&next, base + node, sizeof(next));
    node = next;
  }
  return node;
}

// --- metrics ---------------------------------------------------------------

std::vector<Measurement> throughput_metrics(double elapsed_s, std::uint64_t bytes,
                                            std::uint64_t elements) {
  const double seconds = elapsed_s > 0.0 ? elapsed_s : 1e-12;
  const double gbps = static_cast<double>(bytes) / seconds / 1e9;
  return {Measurement{"effective_bandwidth_gbps", gbps, "GB/s"},
          Measurement{"elapsed_ms", elapsed_s * 1e3, "ms"},
          Measurement{"bytes_transferred", static_cast<double>(bytes), "B"},
          Measurement{"elements", static_cast<double>(elements), "count"}};
}

std::vector<Measurement> latency_metrics(double elapsed_s, std::uint64_t hops) {
  const double seconds = elapsed_s > 0.0 ? elapsed_s : 1e-12;
  return {Measurement{"latency_ns_per_access", seconds * 1e9 / static_cast<double>(hops), "ns"},
          Measurement{"elapsed_ms", elapsed_s * 1e3, "ms"},
          Measurement{"hops", static_cast<double>(hops), "count"}};
}

RunRecord prepare_record(double alloc_ms, double init_ms, std::uint64_t bytes_allocated) {
  RunRecord rec;
  rec.phase = Phase::Prepare;
  rec.run_index = 0;
  rec.thread_id = -1;
  rec.metrics = {Measurement{"alloc_ms", alloc_ms, "ms"},
                 Measurement{"init_ms", init_ms, "ms"},
                 Measurement{"bytes_allocated", static_cast<double>(bytes_allocated), "B"}};
  return rec;
}

RunRecord finalize_record(double verify_ms, bool ok, std::uint64_t checked) {
  RunRecord rec;
  rec.phase = Phase::Finalize;
  rec.run_index = 0;
  rec.thread_id = -1;
  rec.metrics = {Measurement{"verify_ms", verify_ms, "ms"},
                 Measurement{"verify_ok", ok ? 1.0 : 0.0, "bool"},
                 Measurement{"verify_elements_checked", static_cast<double>(checked), "count"}};
  return rec;
}

std::string hex64(std::uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
  return buf;
}

// --- repetition driver -----------------------------------------------------

using RepTiming = parallel::RepTiming;

/// Thin wrapper over the shared harness: one implementation of the barrier logic for
/// the CPU backend and the KV module (see src/parallel_reps.h for why exceptions must
/// not escape a worker).
template <typename Body>
std::vector<RepTiming> run_parallel(int threads, int total_reps, int warmup_reps,
                                    std::function<void()>* gate_warmup,
                                    std::function<void()>* gate_measured, Body&& body,
                                    const std::vector<int>* pin_cpus = nullptr,
                                    std::vector<int>* observed_cpus = nullptr) {
  return parallel::run_repetitions(threads, total_reps, warmup_reps, gate_warmup, gate_measured,
                                   std::forward<Body>(body), pin_cpus, observed_cpus);
}

struct BufferPair {
  Buffer a;
  Buffer b;
  ~BufferPair() {
    free_buffer(a);
    free_buffer(b);
  }
  std::uint64_t allocated() const { return a.bytes + b.bytes; }
};

class CpuBackend : public IBackend {
 public:
  Backend kind() const override { return Backend::Cpu; }

  BackendStatus status() const override {
    return {true, "always available: host threads + anonymous mmap buffers"};
  }

  void run(const RunSpec& spec, const EmitFn& emit) override;
};

void CpuBackend::run(const RunSpec& spec, const EmitFn& emit) {
  const EmitFn& sink_out = emit;
  // Every row states which backend produced it: a concurrent CPU+GPU experiment puts
  // both streams into one raw.csv, and the column must stay unambiguous.
  auto emit_row = [&sink_out](RunRecord rec) {
    rec.backend = Backend::Cpu;
    sink_out(rec);
  };
  const Config& cfg = *spec.cfg;
  const Workload workload = cfg.workload;
  const int threads = std::max(1, spec.threads);
  const int total_reps = cfg.warmup + cfg.repetitions;
  const std::uint64_t stride = cfg.stride_bytes;
  const std::uint64_t stride_words = stride / kAccessWidthBytes;
  const std::uint64_t elements = element_count(cfg.working_set_bytes, stride);
  const std::uint64_t inner_passes =
      std::max<std::uint64_t>(1, (kMinElementsPerRepetition + elements - 1) / elements);

  // Affinity is planned before anything is allocated so that the first touch also
  // happens on the assigned CPU, and the decision is recorded even if the run fails.
  PinPlan pin_plan = plan_pinning(cfg.pin, threads);
  std::vector<int> observed(static_cast<std::size_t>(threads), -1);
  const std::vector<int>* pin_cpus = pin_plan.cpus.empty() ? nullptr : &pin_plan.cpus;
  if (spec.pin != nullptr) {
    spec.pin->policy = std::string(to_string(cfg.pin));
    spec.pin->source = pin_plan.source;
    spec.pin->requested = pin_plan.cpus;
    spec.pin->observed.assign(static_cast<std::size_t>(threads), -1);
  }

  // ---- prepare: allocation ------------------------------------------------
  BufferPair buffers;
  const ScopedTimer alloc_timer;
  buffers.a = allocate_buffer(cfg.working_set_bytes);
  const bool needs_dst = workload == Workload::StreamCopy;
  if (needs_dst) buffers.b = allocate_buffer(cfg.working_set_bytes);
  const double alloc_ms = alloc_timer.elapsed_s() * 1e3;

  // ---- prepare: initialization -------------------------------------------
  const ScopedTimer init_timer;
  std::vector<Region> regions;
  regions.reserve(static_cast<std::size_t>(threads));
  for (int tid = 0; tid < threads; ++tid) {
    regions.push_back(partition(buffers.a, threads, tid, stride));
  }

  std::vector<std::vector<std::uint32_t>> orders;  // per-thread permutations
  std::vector<Chain> chains;                       // per-thread chase cycles
  std::vector<std::uint64_t> hops;                 // per-thread dependent loads
  std::uint64_t expected_read_sum = 0;

  if (workload == Workload::PointerChase) {
    chains.reserve(static_cast<std::size_t>(threads));
    hops.assign(static_cast<std::size_t>(threads), 0);
    for (int tid = 0; tid < threads; ++tid) {
      const Region& r = regions[static_cast<std::size_t>(tid)];
      const std::uint64_t thread_seed = cfg.seed + static_cast<std::uint64_t>(tid);
      chains.push_back(build_chain(r.bytes, stride, thread_seed));
      Buffer view{buffers.a.data + r.offset, static_cast<std::size_t>(r.bytes),
                  buffers.a.hugepage_advised, false};
      install_chain(view, chains.back(), stride);
      const std::uint64_t nodes = chains.back().nodes;
      const std::uint64_t inner =
          std::max<std::uint64_t>(1, kChaseHopsTarget / std::max<std::uint64_t>(1, nodes));
      hops[static_cast<std::size_t>(tid)] = nodes * inner;
    }
  } else {
    fill_words64(buffers.a, stride, cfg.seed);
    if (needs_dst) fill_words64(buffers.b, stride, cfg.seed ^ 0xA5A5A5A5ull);
    if (workload_is_random(workload)) {
      orders.reserve(static_cast<std::size_t>(threads));
      for (int tid = 0; tid < threads; ++tid) {
        const Region& r = regions[static_cast<std::size_t>(tid)];
        orders.push_back(build_permutation(r.elements, cfg.seed + static_cast<std::uint64_t>(tid))
                             .order);
      }
    }
    expected_read_sum = sum_fold64(buffers.a, stride);
  }
  const double init_ms = init_timer.elapsed_s() * 1e3;

  if (spec.inner_passes != nullptr) *spec.inner_passes = inner_passes;

  emit_row(prepare_record(alloc_ms, init_ms, buffers.allocated()));

  if (spec.notes != nullptr) {
    spec.notes->push_back(std::string("buffer: page-aligned anonymous mmap, MADV_HUGEPAGE=") +
                          (buffers.a.hugepage_advised ? "advised" : "not-advised") +
                          "; allocation and initialization are in phase=prepare rows");
    spec.notes->push_back("threads shard the working set into contiguous stride-aligned regions");
    spec.notes->push_back("elements=" + std::to_string(elements) + ", stride=" +
                          std::to_string(stride) + " B, inner_passes_per_repetition=" +
                          std::to_string(inner_passes) +
                          " (so one repetition visits at least " +
                          std::to_string(kMinElementsPerRepetition) + " elements)");
    spec.notes->push_back("read kernels use " + std::to_string(cfg.accumulators) +
                          " independent accumulator(s); 1 measures the serial add chain, "
                          "4/8 measure memory (--accumulators)");
    spec.notes->push_back("verification runs every repetition (reads) or once after the run "
                          "(write/rmw/copy/chase) and is reported as phase=finalize");
    spec.notes->push_back(
        "no CPU affinity or frequency pinning: variance includes scheduler and amd-pstate DVFS "
        "effects; read cv alongside the median (docs/experiment_methodology.md)");
  }

  // ---- measured repetitions ----------------------------------------------
  std::vector<RepTiming> timings;

  if (workload == Workload::PointerChase) {
    timings = run_parallel(threads, total_reps, cfg.warmup, spec.gate_warmup, spec.gate_measured,
                           [&](int tid, int /*rep*/) {
      return chase_region(buffers.a, regions[static_cast<std::size_t>(tid)],
                          hops[static_cast<std::size_t>(tid)]);
    }, pin_cpus, &observed);

    for (int rep = 0; rep < total_reps; ++rep) {
      const bool warm = rep < cfg.warmup;
      const Phase phase = warm ? Phase::Warmup : Phase::Measured;
      const int run_index = warm ? rep : rep - cfg.warmup;
      const RepTiming& t = timings[static_cast<std::size_t>(rep)];

      RunRecord agg;
      agg.run_index = run_index;
      agg.thread_id = -1;
      agg.phase = phase;
      agg.metrics = latency_metrics(t.window_seconds, hops.front());
      emit_row(agg);
      for (int tid = 0; tid < threads; ++tid) {
        RunRecord rec;
        rec.run_index = run_index;
        rec.thread_id = tid;
        rec.phase = phase;
        rec.metrics = latency_metrics(t.per_thread_seconds[static_cast<std::size_t>(tid)],
                                      hops[static_cast<std::size_t>(tid)]);
        emit_row(rec);
      }
    }

    // ---- finalize: chain validity ----------------------------------------
    const ScopedTimer verify_timer;
    std::uint64_t checked = 0;
    for (std::size_t tid = 0; tid < chains.size(); ++tid) {
      checked += chains[tid].nodes;
      if (!is_hamiltonian_cycle(chains[tid])) {
        emit_row(finalize_record(verify_timer.elapsed_s() * 1e3, false, checked));
        throw Error(ErrorCode::Verification,
                    "pointer_chase chain for thread " + std::to_string(tid) +
                        " is not a single Hamiltonian cycle; latency numbers would be meaningless");
      }
    }
    emit_row(finalize_record(verify_timer.elapsed_s() * 1e3, true, checked));
    if (spec.pin != nullptr) spec.pin->observed = observed;
    return;
  }

  const std::uint64_t total_passes = static_cast<std::uint64_t>(total_reps) * inner_passes;
  const bool random_order = workload_is_random(workload);

  timings = run_parallel(threads, total_reps, cfg.warmup, spec.gate_warmup, spec.gate_measured,
                         [&](int tid, int rep) -> std::uint64_t {
    const Region& r = regions[static_cast<std::size_t>(tid)];
    const std::uint32_t* order =
        random_order ? orders[static_cast<std::size_t>(tid)].data() : nullptr;
    std::uint64_t acc = 0;
    for (std::uint64_t pass = 0; pass < inner_passes; ++pass) {
      // Value stored by write workloads depends only on the global pass index, so
      // it can be recomputed exactly for verification.
      const std::uint64_t global_pass =
          static_cast<std::uint64_t>(rep) * inner_passes + pass;
      switch (workload) {
        case Workload::SequentialRead:
        case Workload::StridedRead:
        case Workload::RandomRead:
          acc += read_region(buffers.a, r, stride_words, order, cfg.accumulators);
          break;
        case Workload::SequentialWrite:
        case Workload::StridedWrite:
        case Workload::RandomWrite:
          write_region(buffers.a, r, stride_words, order,
                       expected_word64(cfg.seed, global_pass));
          break;
        case Workload::SequentialRmw:
          rmw_region(buffers.a, r);
          break;
        case Workload::StreamCopy:
          copy_region(buffers.a, buffers.b, r, stride_words);
          break;
        case Workload::PointerChase:
          break;  // handled above
        // KV-shaped operations have their own driver (src/kv) with block geometry,
        // selection and reference validation. Reaching this switch would mean the
        // generic memory backend was asked to run a KV workload, which cannot be
        // measured with stride/thread parameters alone.
        case Workload::KvFullBlockScan:
        case Workload::KvBlockScoring:
        case Workload::KvTopKSelection:
        case Workload::KvGatherBlocks:
        case Workload::KvCopyCompact:
        case Workload::KvQuantDequant:
        case Workload::KvMetadataTraversal:
          throw Error(ErrorCode::Config,
                      std::string("workload '") + std::string(to_string(workload)) +
                          "' is a KV-shaped operation and runs through 'uma-bench kv', not the "
                          "generic memory backend");
        case Workload::GpuEmptyDispatch:
          throw Error(ErrorCode::Config,
                      "'empty-dispatch' is a GPU calibration workload (Vulkan only): run "
                      "'uma-bench gpu --workload empty-dispatch'");
      }
    }
    return acc;
  }, pin_cpus, &observed);

  // ---- emit rows, verifying reads as they arrive -------------------------
  const std::uint64_t expected_rep_sum = expected_read_sum * inner_passes;
  const bool verify_reads = workload_is_read(workload) && workload != Workload::StreamCopy;

  for (int rep = 0; rep < total_reps; ++rep) {
    const bool warm = rep < cfg.warmup;
    const Phase phase = warm ? Phase::Warmup : Phase::Measured;
    const int run_index = warm ? rep : rep - cfg.warmup;
    const RepTiming& t = timings[static_cast<std::size_t>(rep)];

    if (verify_reads) {
      std::uint64_t got = 0;
      for (std::uint64_t acc : t.per_thread_acc) got += acc;
      if (got != expected_rep_sum) {
        throw Error(ErrorCode::Verification,
                    std::string("read verification failed on repetition ") + std::to_string(rep) +
                        ": accumulator sum " + hex64(got) + " != expected " +
                        hex64(expected_rep_sum) + " (elements=" + std::to_string(elements) +
                        ", inner_passes=" + std::to_string(inner_passes) +
                        "); the measured loops did not touch the buffer as defined");
      }
    }

    const std::uint64_t bytes_agg =
        counted_bytes_per_pass(workload, cfg.working_set_bytes, stride) * inner_passes;
    const std::uint64_t elements_agg = elements * inner_passes;

    RunRecord agg;
    agg.run_index = run_index;
    agg.thread_id = -1;
    agg.phase = phase;
    agg.metrics = throughput_metrics(t.window_seconds, bytes_agg, elements_agg);
    emit_row(agg);

    for (int tid = 0; tid < threads; ++tid) {
      const Region& r = regions[static_cast<std::size_t>(tid)];
      RunRecord rec;
      rec.run_index = run_index;
      rec.thread_id = tid;
      rec.phase = phase;
      rec.metrics = throughput_metrics(t.per_thread_seconds[static_cast<std::size_t>(tid)],
                                       counted_bytes_per_pass(workload, r.bytes, stride) * inner_passes,
                                       r.elements * inner_passes);
      emit_row(rec);
    }
  }

  // ---- finalize: content verification ------------------------------------
  const ScopedTimer verify_timer;
  std::uint64_t mismatches = 0;
  std::uint64_t first_bad_slot = 0;
  std::uint64_t expected_value = 0;
  std::uint64_t actual_value = 0;

  for (std::uint64_t slot = 0; slot < elements; ++slot) {
    const std::byte* p = buffers.a.data + static_cast<std::size_t>(slot * stride);
    switch (workload) {
      case Workload::SequentialWrite:
      case Workload::StridedWrite:
      case Workload::RandomWrite: {
        expected_value = expected_word64(cfg.seed, total_passes - 1);
        std::memcpy(&actual_value, p, sizeof(actual_value));
        break;
      }
      case Workload::SequentialRmw: {
        expected_value = expected_after_rmw(cfg.seed, slot, total_passes);
        std::memcpy(&actual_value, p, sizeof(actual_value));
        break;
      }
      case Workload::StreamCopy: {
        const std::byte* q = buffers.b.data + static_cast<std::size_t>(slot * stride);
        std::memcpy(&expected_value, p, sizeof(expected_value));
        std::memcpy(&actual_value, q, sizeof(actual_value));
        break;
      }
      default:
        continue;  // read workloads are verified per repetition above
    }
    if (actual_value != expected_value) {
      if (mismatches == 0) first_bad_slot = slot;
      ++mismatches;
    }
  }

  const double verify_ms = verify_timer.elapsed_s() * 1e3;
  if (mismatches != 0) {
    emit_row(finalize_record(verify_ms, false, elements));
    throw Error(ErrorCode::Verification,
                std::string("content verification failed for workload ") +
                    std::string(to_string(workload)) + ": " + std::to_string(mismatches) +
                    " of " + std::to_string(elements) + " elements differ (first at slot " +
                    std::to_string(first_bad_slot) + ", found " + hex64(actual_value) +
                    ", expected " + hex64(expected_value) +
                    "); the reported throughput would be meaningless");
  }
  emit_row(finalize_record(verify_ms, true, elements));

  if (spec.pin != nullptr) spec.pin->observed = observed;
}

}  // namespace

std::unique_ptr<IBackend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

}  // namespace umb
