#pragma once
// Deterministic chunked reduction over path indices.
//
// Paths [0, n) are cut into chunks of kPathsPerChunk, a constant that does not
// depend on the thread count. Each chunk reduces its paths, in path order, into
// its own accumulator; the accumulators are then merged on the calling thread in
// chunk order. Every floating-point operation and its order is therefore fixed by
// n alone, so the result is bit-identical for any pool size, any scheduling, and
// with no pool at all.
//
// The flip side: a chunked mean is not bit-identical to a single sequential pass
// over all n paths (Welford merges round differently from Welford adds). The
// serial path (pool == nullptr) uses the same chunks, so it matches the threaded
// one, not the old sequential accumulation.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mcr/thread_pool.hpp"

namespace mcr {

// 16384 paths: large enough that the per-chunk overhead (one task dispatch, one
// merge, one small allocation in simulate_pnl) is noise, small enough that 1M
// paths still make 62 chunks to spread over the threads. Changing it changes
// result bits.
inline constexpr std::uint64_t kPathsPerChunk = std::uint64_t{1} << 14;

[[nodiscard]] constexpr std::uint64_t chunk_count(std::uint64_t n_paths) noexcept {
  return n_paths / kPathsPerChunk + (n_paths % kPathsPerChunk != 0);
}

struct PathRange {
  std::uint64_t first;
  std::uint64_t last;
};

[[nodiscard]] constexpr PathRange chunk_range(std::uint64_t chunk, std::uint64_t n_paths) noexcept {
  const std::uint64_t first = chunk * kPathsPerChunk;
  const std::uint64_t last = n_paths - first < kPathsPerChunk ? n_paths : first + kPathsPerChunk;
  return {first, last};
}

// Calls f(chunk, range) for every chunk of [0, n_paths), on `pool` if given,
// otherwise in order on the calling thread.
template <class F>
void for_each_chunk(ThreadPool* pool, std::uint64_t n_paths, F&& f) {
  const std::uint64_t chunks = chunk_count(n_paths);
  auto body = [&](std::size_t c) { f(std::uint64_t{c}, chunk_range(c, n_paths)); };
  if (pool != nullptr) {
    pool->parallel_for(static_cast<std::size_t>(chunks), body);
  } else {
    for (std::uint64_t c = 0; c < chunks; ++c) body(static_cast<std::size_t>(c));
  }
}

// Reduces every chunk with reduce(range) -> Acc, then folds the results left to
// right with merge(Acc&, const Acc&). Acc must be default-constructible; the fold
// starts from Acc{}.
//
// Each chunk builds its accumulator in a local and stores it once, so threads do
// not share cache lines while they work.
template <class Acc, class Reduce, class Merge>
[[nodiscard]] Acc reduce_chunks(ThreadPool* pool, std::uint64_t n_paths, Reduce&& reduce,
                                Merge&& merge) {
  std::vector<Acc> parts(static_cast<std::size_t>(chunk_count(n_paths)));
  for_each_chunk(pool, n_paths, [&](std::uint64_t c, PathRange r) {
    parts[static_cast<std::size_t>(c)] = reduce(r);
  });
  Acc total{};
  for (const Acc& p : parts) merge(total, p);
  return total;
}

}  // namespace mcr
