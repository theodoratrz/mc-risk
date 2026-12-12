#pragma once
// Philox4x32-10 counter-based RNG (Salmon et al., "Parallel Random Numbers:
// As Easy as 1, 2, 3", SC'11). Output is a pure function of (key, counter),
// so any sample can be addressed by index with no shared state. That is what
// lets us give every Monte Carlo path its own stream and get identical
// results regardless of thread count or scheduling.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "mcr/fastmath.hpp"

namespace mcr {

struct Philox4x32 {
  using Counter = std::array<std::uint32_t, 4>;
  using Key = std::array<std::uint32_t, 2>;

  static constexpr std::uint32_t kM0 = 0xD2511F53u;
  static constexpr std::uint32_t kM1 = 0xCD9E8D57u;
  static constexpr std::uint32_t kW0 = 0x9E3779B9u;  // golden ratio
  static constexpr std::uint32_t kW1 = 0xBB67AE85u;  // sqrt(3) - 1
  static constexpr int kRounds = 10;

  [[nodiscard]] static constexpr Counter generate(Counter c, Key k) noexcept {
    for (int r = 0; r < kRounds; ++r) {
      c = round(c, k);
      k[0] += kW0;
      k[1] += kW1;
    }
    return c;
  }

 private:
  static constexpr void mulhilo(std::uint32_t a, std::uint32_t b, std::uint32_t& hi,
                                std::uint32_t& lo) noexcept {
    const std::uint64_t p = static_cast<std::uint64_t>(a) * b;
    hi = static_cast<std::uint32_t>(p >> 32);
    lo = static_cast<std::uint32_t>(p);
  }

  static constexpr Counter round(const Counter& c, const Key& k) noexcept {
    std::uint32_t hi0{}, lo0{}, hi1{}, lo1{};
    mulhilo(kM0, c[0], hi0, lo0);
    mulhilo(kM1, c[2], hi1, lo1);
    return {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
  }
};

// Known-answer tests from the Random123 reference vectors, checked at compile time.
static_assert(Philox4x32::generate({0, 0, 0, 0}, {0, 0}) ==
              Philox4x32::Counter{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u});
static_assert(Philox4x32::generate({0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
                                   {0xffffffffu, 0xffffffffu}) ==
              Philox4x32::Counter{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu});
static_assert(Philox4x32::generate({0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u},
                                   {0xa4093822u, 0x299f31d0u}) ==
              Philox4x32::Counter{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u});

// ---- building blocks shared by PhiloxRng and the batched kernels ----
// Every engine goes through these, so a path's random numbers are the same
// floating-point expressions whether they come from PhiloxRng or from a batch.

// Block `block` of stream `stream`: Philox(counter = {block_lo, block_hi,
// stream_lo, stream_hi}, key = seed), as two 64-bit words.
struct Block128 {
  std::uint64_t lo;
  std::uint64_t hi;
};

[[nodiscard]] constexpr Block128 philox_block(std::uint64_t seed, std::uint64_t stream,
                                              std::uint64_t block) noexcept {
  const auto o = Philox4x32::generate(
      {static_cast<std::uint32_t>(block), static_cast<std::uint32_t>(block >> 32),
       static_cast<std::uint32_t>(stream), static_cast<std::uint32_t>(stream >> 32)},
      {static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)});
  return {static_cast<std::uint64_t>(o[0]) | (static_cast<std::uint64_t>(o[1]) << 32),
          static_cast<std::uint64_t>(o[2]) | (static_cast<std::uint64_t>(o[3]) << 32)};
}

// philox_block for N consecutive streams [first, first + N) at once, written as
// a structure of arrays: rounds in the outer loop, streams in the inner one, so
// the compiler vectorises the 32x32->64 multiplies across streams. Bit-identical
// to N calls of philox_block (tested). It needs enough independent streams to
// hide the 10-round dependency chain: on Apple M-series N = 64 is 2x faster than
// philox_block, while N = 16 is slower.
template <std::size_t N>
void philox_blocks(std::uint64_t seed, std::uint64_t first, std::uint64_t block,
                   std::uint64_t* lo, std::uint64_t* hi) noexcept {
  std::uint32_t c0[N], c1[N], c2[N], c3[N];
  for (std::size_t j = 0; j < N; ++j) {
    const std::uint64_t s = first + j;
    c0[j] = static_cast<std::uint32_t>(block);
    c1[j] = static_cast<std::uint32_t>(block >> 32);
    c2[j] = static_cast<std::uint32_t>(s);
    c3[j] = static_cast<std::uint32_t>(s >> 32);
  }
  std::uint32_t k0 = static_cast<std::uint32_t>(seed);
  std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32);
  for (int r = 0; r < Philox4x32::kRounds; ++r) {
    for (std::size_t j = 0; j < N; ++j) {
      const std::uint64_t p0 = std::uint64_t{Philox4x32::kM0} * c0[j];
      const std::uint64_t p1 = std::uint64_t{Philox4x32::kM1} * c2[j];
      const auto n0 = static_cast<std::uint32_t>(p1 >> 32) ^ c1[j] ^ k0;
      const auto n2 = static_cast<std::uint32_t>(p0 >> 32) ^ c3[j] ^ k1;
      c1[j] = static_cast<std::uint32_t>(p1);
      c3[j] = static_cast<std::uint32_t>(p0);
      c0[j] = n0;
      c2[j] = n2;
    }
    k0 += Philox4x32::kW0;
    k1 += Philox4x32::kW1;
  }
  for (std::size_t j = 0; j < N; ++j) {
    lo[j] = static_cast<std::uint64_t>(c0[j]) | (static_cast<std::uint64_t>(c1[j]) << 32);
    hi[j] = static_cast<std::uint64_t>(c2[j]) | (static_cast<std::uint64_t>(c3[j]) << 32);
  }
}

// Uniform on (0, 1] from the top 53 bits; never 0, so log() is safe.
[[nodiscard]] constexpr double to_unit_open0(std::uint64_t x) noexcept {
  return static_cast<double>((x >> 11) + 1) * 0x1.0p-53;
}

// Uniform on [0, 1) from the top 53 bits.
[[nodiscard]] constexpr double to_unit(std::uint64_t x) noexcept {
  return static_cast<double>(x >> 11) * 0x1.0p-53;
}

// Box-Muller from u1 in (0, 1] and u2 in [0, 1): the pair is
// (radius * cos(2 pi u2), radius * sin(2 pi u2)), with the vectorisable math of
// mcr/fastmath.hpp. A caller that needs only the cosine lets the compiler drop
// the sine.
[[nodiscard]] MCR_HD inline double box_muller_radius(double u1) noexcept {
  return std::sqrt(-2.0 * math::log(u1));
}
[[nodiscard]] MCR_HD inline math::SinCos box_muller_angle(double u2) noexcept {
  return math::sincos_2pi(u2);
}

// Sequential generator over one (seed, stream) pair. Each block of 128 random
// bits is Philox(counter = {block_lo, block_hi, stream_lo, stream_hi}, key = seed).
// Use stream = path index to give every path an independent, addressable sequence.
class PhiloxRng {
 public:
  constexpr PhiloxRng(std::uint64_t seed, std::uint64_t stream) noexcept
      : seed_(seed), stream_(stream) {}

  [[nodiscard]] std::uint64_t next_u64() noexcept {
    if (pos_ == 2) refill();
    return buf_[pos_++];
  }

  // Uniform on (0, 1]; 53 random bits, never returns 0 so log() is safe.
  [[nodiscard]] double uniform_open0() noexcept { return to_unit_open0(next_u64()); }

  // Uniform on [0, 1).
  [[nodiscard]] double uniform() noexcept { return to_unit(next_u64()); }

  // Standard normal via Box-Muller. Produces two per pair of uniforms
  // (exactly one Philox block), caching the second.
  [[nodiscard]] double normal() noexcept {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    const double u1 = uniform_open0();
    const double u2 = uniform();
    const double r = box_muller_radius(u1);
    const math::SinCos a = box_muller_angle(u2);
    spare_ = r * a.sin;
    has_spare_ = true;
    return r * a.cos;
  }

 private:
  void refill() noexcept {
    const Block128 b = philox_block(seed_, stream_, block_);
    buf_[0] = b.lo;
    buf_[1] = b.hi;
    ++block_;
    pos_ = 0;
  }

  std::uint64_t seed_;
  std::uint64_t stream_;
  std::uint64_t block_ = 0;
  std::array<std::uint64_t, 2> buf_{};
  std::size_t pos_ = 2;  // forces a refill on first use
  double spare_ = 0.0;
  bool has_spare_ = false;
};

}  // namespace mcr
