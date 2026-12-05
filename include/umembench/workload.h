#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace umb {

/// Page-aligned buffer. Explicit alloc/free instead of RAII so that allocation
/// failures surface as umb::Error with the requested size in the message.
struct Buffer {
  std::byte* data = nullptr;
  std::size_t bytes = 0;
  bool hugepage_advised = false;  // madvise(MADV_HUGEPAGE) succeeded
  bool zeroed = false;            // mmap gave fresh zero pages
};

Buffer allocate_buffer(std::size_t bytes, std::size_t alignment = 4096);
void free_buffer(Buffer& buf) noexcept;

/// Deterministic 64-bit content: element i = expected_word64(seed, i).
/// Identical on every machine and run, so a mismatch means a real bug.
void fill_words64(Buffer& buf, std::uint64_t stride_bytes, std::uint64_t seed);
std::uint64_t expected_word64(std::uint64_t seed, std::uint64_t slot);

/// Sum of every 64-bit element (wrapping), used as the read-verification reference.
/// Accumulation is additive rather than XOR so that an even number of identical
/// passes cannot cancel out.
std::uint64_t sum_fold64(const Buffer& buf, std::uint64_t stride_bytes);

/// 32-bit content for the GPU backend, whose kernel reads `uint` words.
void fill_words(Buffer& buf, std::uint64_t stride_bytes, std::uint64_t seed);
std::uint32_t xor_fold(const Buffer& buf, std::uint64_t stride_bytes);

/// Increment applied by the sequential read-modify-write workload, once per pass.
constexpr std::uint64_t kRmwIncrement = 0x9E3779B97F4A7C15ull;
/// Expected element value after `passes` read-modify-write passes.
std::uint64_t expected_after_rmw(std::uint64_t seed, std::uint64_t slot, std::uint64_t passes);

/// A seeded visit order over `nodes` slots; a permutation, so every slot is visited
/// exactly once per pass (no revisits, no misses).
struct Permutation {
  std::vector<std::uint32_t> order;
  std::uint64_t nodes = 0;
};
Permutation build_permutation(std::uint64_t nodes, std::uint64_t seed);

/// True when `order` is a permutation of 0..nodes-1.
bool is_permutation(const std::vector<std::uint32_t>& order, std::uint64_t nodes);

/// Single Hamiltonian cycle over `nodes` slots (a pointer-chase chain that visits
/// every slot exactly once before returning to the start).
struct Chain {
  std::vector<std::uint32_t> next_slot;
  std::uint64_t nodes = 0;
  std::uint64_t working_bytes = 0;
};

Chain build_chain(std::uint64_t working_bytes, std::uint64_t stride_bytes, std::uint64_t seed);

/// True when following `next_slot` from slot 0 returns to slot 0 after exactly
/// `nodes` hops — i.e. one closed cycle covering every slot.
bool is_hamiltonian_cycle(const Chain& chain);

/// Writes the chain into the buffer as 8-byte byte-offsets, so a chase needs only
/// one dependent load per hop.
void install_chain(Buffer& buf, const Chain& chain, std::uint64_t stride_bytes);

}  // namespace umb
