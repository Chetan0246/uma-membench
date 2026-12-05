#include "umembench/workload.h"

#include <sys/mman.h>

#include <cerrno>
#include <cstdint>
#include <cstring>

#include "umembench/config.h"
#include "umembench/error.h"

namespace umb {
namespace {

inline std::uint64_t mix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

inline std::uint32_t mix32(std::uint64_t x) {
  const std::uint64_t h = mix64(x);
  return static_cast<std::uint32_t>(h ^ (h >> 32));
}

inline std::byte* slot_ptr(Buffer& buf, std::uint64_t slot, std::uint64_t stride) {
  return buf.data + static_cast<std::size_t>(slot * stride);
}

inline std::uint64_t seed_step() { return 0x9E3779B97F4A7C15ull; }

}  // namespace

Buffer allocate_buffer(std::size_t bytes, std::size_t /*alignment*/) {
  if (bytes == 0) throw Error(ErrorCode::Runtime, "allocate_buffer: zero bytes requested");
  void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    throw Error(ErrorCode::Runtime, "mmap of " + human_bytes(bytes) + " failed: " +
                                        std::string(std::strerror(errno)) +
                                        " (lower --size or close other applications)");
  }
  Buffer buf;
  buf.data = static_cast<std::byte*>(p);
  buf.bytes = bytes;
  buf.zeroed = true;  // anonymous pages are zero-filled on first touch
  buf.hugepage_advised = (::madvise(p, bytes, MADV_HUGEPAGE) == 0);
  return buf;
}

void free_buffer(Buffer& buf) noexcept {
  if (buf.data != nullptr && buf.bytes > 0) {
    ::munmap(buf.data, buf.bytes);
  }
  buf = Buffer{};
}

std::uint64_t expected_word64(std::uint64_t seed, std::uint64_t slot) {
  return mix64(seed + slot * seed_step());
}

void fill_words64(Buffer& buf, std::uint64_t stride_bytes, std::uint64_t seed) {
  const std::uint64_t elements = buf.bytes / stride_bytes;
  for (std::uint64_t i = 0; i < elements; ++i) {
    const std::uint64_t value = expected_word64(seed, i);
    std::memcpy(slot_ptr(buf, i, stride_bytes), &value, sizeof(value));
  }
}

std::uint64_t sum_fold64(const Buffer& buf, std::uint64_t stride_bytes) {
  const std::uint64_t elements = buf.bytes / stride_bytes;
  std::uint64_t acc = 0;
  for (std::uint64_t i = 0; i < elements; ++i) {
    std::uint64_t v = 0;
    std::memcpy(&v, buf.data + static_cast<std::size_t>(i * stride_bytes), sizeof(v));
    acc += v;
  }
  return acc;
}

void fill_words(Buffer& buf, std::uint64_t stride_bytes, std::uint64_t seed) {
  const std::uint64_t elements = buf.bytes / stride_bytes;
  for (std::uint64_t i = 0; i < elements; ++i) {
    const std::uint32_t value = mix32(seed + i * seed_step());
    std::memcpy(slot_ptr(buf, i, stride_bytes), &value, sizeof(value));
  }
}

std::uint32_t xor_fold(const Buffer& buf, std::uint64_t stride_bytes) {
  const std::uint64_t elements = buf.bytes / stride_bytes;
  std::uint32_t acc = 0;
  for (std::uint64_t i = 0; i < elements; ++i) {
    std::uint32_t v = 0;
    std::memcpy(&v, buf.data + static_cast<std::size_t>(i * stride_bytes), sizeof(v));
    acc ^= v;
  }
  return acc;
}

std::uint64_t expected_after_rmw(std::uint64_t seed, std::uint64_t slot, std::uint64_t passes) {
  return expected_word64(seed, slot) + passes * kRmwIncrement;
}

Permutation build_permutation(std::uint64_t nodes, std::uint64_t seed) {
  if (nodes == 0) throw Error(ErrorCode::Config, "build_permutation: empty working set");
  if (nodes > 0xFFFFFFFFull) {
    throw Error(ErrorCode::Config, "build_permutation: more than 2^32-1 slots is unsupported");
  }
  Permutation perm;
  perm.nodes = nodes;
  perm.order.resize(static_cast<std::size_t>(nodes));
  for (std::uint64_t i = 0; i < nodes; ++i) {
    perm.order[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
  }
  std::uint64_t state = seed;
  for (std::uint64_t i = nodes; i > 1; --i) {
    state = mix64(state);
    const std::uint64_t j = state % i;
    std::swap(perm.order[static_cast<std::size_t>(i - 1)],
              perm.order[static_cast<std::size_t>(j)]);
  }
  return perm;
}

bool is_permutation(const std::vector<std::uint32_t>& order, std::uint64_t nodes) {
  if (order.size() != nodes) return false;
  std::vector<bool> seen(static_cast<std::size_t>(nodes), false);
  for (const std::uint32_t slot : order) {
    if (slot >= nodes) return false;
    if (seen[slot]) return false;
    seen[slot] = true;
  }
  return true;
}

Chain build_chain(std::uint64_t working_bytes, std::uint64_t stride_bytes, std::uint64_t seed) {
  if (stride_bytes == 0 || working_bytes % stride_bytes != 0) {
    throw Error(ErrorCode::Config, "build_chain: working_bytes must be a multiple of stride");
  }
  const Permutation perm = build_permutation(working_bytes / stride_bytes, seed);
  Chain chain;
  chain.nodes = perm.nodes;
  chain.working_bytes = working_bytes;
  chain.next_slot.resize(static_cast<std::size_t>(perm.nodes));
  for (std::uint64_t i = 0; i < perm.nodes; ++i) {
    const std::uint32_t from = perm.order[static_cast<std::size_t>(i)];
    const std::uint32_t to = perm.order[static_cast<std::size_t>((i + 1) % perm.nodes)];
    chain.next_slot[from] = to;
  }
  return chain;
}

bool is_hamiltonian_cycle(const Chain& chain) {
  if (chain.nodes == 0 || chain.next_slot.size() != chain.nodes) return false;
  std::uint32_t slot = 0;
  for (std::uint64_t hops = 0; hops < chain.nodes; ++hops) {
    if (slot >= chain.nodes) return false;
    slot = chain.next_slot[slot];
  }
  return slot == 0;
}

void install_chain(Buffer& buf, const Chain& chain, std::uint64_t stride_bytes) {
  for (std::uint32_t slot = 0; slot < chain.nodes; ++slot) {
    const std::uint64_t next_offset =
        static_cast<std::uint64_t>(chain.next_slot[slot]) * stride_bytes;
    std::memcpy(slot_ptr(buf, slot, stride_bytes), &next_offset, sizeof(next_offset));
  }
}

}  // namespace umb
