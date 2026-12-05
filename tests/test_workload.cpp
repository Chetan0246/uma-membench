#include <cstdint>
#include <cstring>
#include <vector>

#include "test_framework.h"
#include "umembench/config.h"
#include "umembench/error.h"
#include "umembench/types.h"
#include "umembench/workload.h"

using namespace umb;

namespace {

/// Counts distinct slots visited by walking the in-memory chain once.
std::uint64_t walk_installed_chain(const Buffer& buf, std::uint64_t nodes) {
  std::uint64_t offset = 0;
  std::uint64_t visits = 0;
  do {
    std::uint64_t next = 0;
    std::memcpy(&next, buf.data + offset, sizeof(next));
    offset = next;
    ++visits;
    if (visits > nodes + 1) break;  // runaway chain guard
  } while (offset != 0);
  return visits;
}

}  // namespace

TEST(allocate_buffer_is_page_aligned_and_zeroed) {
  Buffer b = allocate_buffer(1u << 20);
  CHECK(b.data != nullptr);
  CHECK(b.bytes == (1u << 20));
  CHECK(reinterpret_cast<std::uintptr_t>(b.data) % 4096 == 0);
  CHECK(b.zeroed);
  std::uint64_t first = 1;
  std::memcpy(&first, b.data, sizeof(first));
  CHECK(first == 0);
  free_buffer(b);
  CHECK(b.data == nullptr);
  CHECK(b.bytes == 0);
}

TEST(fill_words64_is_deterministic_and_seed_sensitive) {
  Buffer a = allocate_buffer(256 * 1024);
  Buffer b = allocate_buffer(256 * 1024);
  fill_words64(a, 64, 4242);
  fill_words64(b, 64, 4242);
  CHECK(sum_fold64(a, 64) == sum_fold64(b, 64));
  fill_words64(b, 64, 4243);
  CHECK(sum_fold64(a, 64) != sum_fold64(b, 64));
  free_buffer(a);
  free_buffer(b);
}

TEST(fill_matches_the_closed_form_used_for_verification) {
  Buffer buf = allocate_buffer(64 * 1024);
  fill_words64(buf, 64, 777);
  for (std::uint64_t slot = 0; slot < 3; ++slot) {
    std::uint64_t stored = 0;
    std::memcpy(&stored, buf.data + slot * 64, sizeof(stored));
    CHECK(stored == expected_word64(777, slot));
  }
  // Only the 8 bytes at each slot are written; the stride gap stays zero.
  std::uint64_t gap = 1;
  std::memcpy(&gap, buf.data + 8, sizeof(gap));
  CHECK(gap == 0);
  free_buffer(buf);
}

TEST(sum_fold64_does_not_cancel_like_xor) {
  // Two identical passes must double the sum, not cancel it (that is why read
  // verification accumulates additively).
  Buffer buf = allocate_buffer(32 * 1024);
  fill_words64(buf, 64, 1234);
  const std::uint64_t once = sum_fold64(buf, 64);
  CHECK(once != 0);
  CHECK(once + once != 0);
  free_buffer(buf);
}

TEST(rmw_closed_form_matches_repeated_addition) {
  Buffer buf = allocate_buffer(16 * 1024);
  fill_words64(buf, 8, 99);
  auto* words = reinterpret_cast<std::uint64_t*>(buf.data);
  constexpr std::uint64_t kPasses = 5;
  for (std::uint64_t pass = 0; pass < kPasses; ++pass) {
    for (std::uint64_t i = 0; i < buf.bytes / 8; ++i) words[i] += kRmwIncrement;
  }
  for (std::uint64_t slot = 0; slot < 5; ++slot) {
    CHECK(words[slot] == expected_after_rmw(99, slot, kPasses));
  }
  free_buffer(buf);
}

TEST(permutation_is_complete_and_seeded) {
  const Permutation p = build_permutation(4096, 7);
  CHECK(p.nodes == 4096);
  CHECK(p.order.size() == 4096);
  CHECK(is_permutation(p.order, 4096));

  const Permutation same = build_permutation(4096, 7);
  CHECK(p.order == same.order);

  const Permutation other = build_permutation(4096, 8);
  CHECK(p.order != other.order);
  CHECK(is_permutation(other.order, 4096));
}

TEST(permutation_guards_its_inputs) {
  CHECK_THROWS_CODE(build_permutation(0, 1), ErrorCode::Config);
  std::vector<std::uint32_t> duplicated{0, 0, 1};
  CHECK(!is_permutation(duplicated, 3));
  std::vector<std::uint32_t> out_of_range{0, 1, 5};
  CHECK(!is_permutation(out_of_range, 3));
  CHECK(!is_permutation(std::vector<std::uint32_t>{0, 1}, 3));
}

TEST(chain_is_a_single_hamiltonian_cycle) {
  const std::uint64_t stride = 64;
  const std::uint64_t bytes = 64 * 1024;  // 1024 nodes
  const Chain chain = build_chain(bytes, stride, 99);
  CHECK(chain.nodes == 1024);
  CHECK(is_hamiltonian_cycle(chain));

  std::vector<bool> seen(chain.nodes, false);
  std::uint32_t slot = 0;
  for (std::uint64_t i = 0; i < chain.nodes; ++i) {
    CHECK(!seen[slot]);
    seen[slot] = true;
    slot = chain.next_slot[slot];
  }
  CHECK(slot == 0);
}

TEST(installed_chain_walks_every_slot) {
  const std::uint64_t stride = 64;
  const std::uint64_t bytes = 64 * 1024;
  Buffer buf = allocate_buffer(bytes);
  const Chain chain = build_chain(bytes, stride, 1234);
  install_chain(buf, chain, stride);
  CHECK(walk_installed_chain(buf, chain.nodes) == chain.nodes);
  free_buffer(buf);
}

TEST(chain_rejects_inconsistent_sizes) {
  CHECK_THROWS_CODE(build_chain(1000, 64, 1), ErrorCode::Config);
  CHECK_THROWS_CODE(build_chain(0, 64, 1), ErrorCode::Config);
}

TEST(transfer_definitions_are_complete_and_counted_bytes_are_consistent) {
  const Workload all[] = {Workload::SequentialRead,  Workload::SequentialWrite,
                          Workload::SequentialRmw,   Workload::StridedRead,
                          Workload::StridedWrite,    Workload::RandomRead,
                          Workload::RandomWrite,     Workload::PointerChase,
                          Workload::StreamCopy};
  for (const Workload w : all) {
    CHECK(!transfer_definition(w).empty());
    const std::uint64_t ws = 1u << 20;
    const std::uint64_t bytes = counted_bytes_per_pass(w, ws, 8);
    if (w == Workload::SequentialRmw || w == Workload::StreamCopy) {
      CHECK(bytes == 2 * ws);  // read + write counted once each
    } else if (w == Workload::PointerChase) {
      CHECK(bytes == 0);  // latency workload: no throughput claim
    } else {
      CHECK(bytes == ws);
    }

    // At 64 B stride only 1 element in 8 is counted: useful bytes, not traffic.
    const std::uint64_t strided = counted_bytes_per_pass(w, ws, 64);
    if (w == Workload::PointerChase) {
      CHECK(strided == 0);
    } else {
      CHECK(strided == (w == Workload::SequentialRmw || w == Workload::StreamCopy ? ws / 4
                                                                                  : ws / 8));
    }
  }
}
