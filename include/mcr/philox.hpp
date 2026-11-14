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
#include <numbers>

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

// Sequential generator over one (seed, stream) pair. Each block of 128 random
// bits is Philox(counter = {block_lo, block_hi, stream_lo, stream_hi}, key = seed).
// Use stream = path index to give every path an independent, addressable sequence.
class PhiloxRng {
 public:
  constexpr PhiloxRng(std::uint64_t seed, std::uint64_t stream) noexcept
      : key_{lo32(seed), hi32(seed)}, stream_{lo32(stream), hi32(stream)} {}

  [[nodiscard]] std::uint64_t next_u64() noexcept {
    if (pos_ == 2) refill();
    return buf_[pos_++];
  }

  // Uniform on (0, 1]; 53 random bits, never returns 0 so log() is safe.
  [[nodiscard]] double uniform_open0() noexcept { return to_unit_open0(next_u64()); }

  // Uniform on [0, 1).
  [[nodiscard]] double uniform() noexcept {
    return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
  }

  // Standard normal via Box-Muller. Produces two per pair of uniforms
  // (exactly one Philox block), caching the second.
  [[nodiscard]] double normal() noexcept {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    const double u1 = uniform_open0();
    const double u2 = uniform();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * std::numbers::pi * u2;
    spare_ = r * std::sin(theta);
    has_spare_ = true;
    return r * std::cos(theta);
  }

 private:
  static constexpr std::uint32_t lo32(std::uint64_t x) noexcept {
    return static_cast<std::uint32_t>(x);
  }
  static constexpr std::uint32_t hi32(std::uint64_t x) noexcept {
    return static_cast<std::uint32_t>(x >> 32);
  }
  static double to_unit_open0(std::uint64_t x) noexcept {
    return static_cast<double>((x >> 11) + 1) * 0x1.0p-53;
  }

  void refill() noexcept {
    const auto o = Philox4x32::generate({lo32(block_), hi32(block_), stream_[0], stream_[1]}, key_);
    buf_[0] = static_cast<std::uint64_t>(o[0]) | (static_cast<std::uint64_t>(o[1]) << 32);
    buf_[1] = static_cast<std::uint64_t>(o[2]) | (static_cast<std::uint64_t>(o[3]) << 32);
    ++block_;
    pos_ = 0;
  }

  Philox4x32::Key key_;
  std::array<std::uint32_t, 2> stream_;
  std::uint64_t block_ = 0;
  std::array<std::uint64_t, 2> buf_{};
  std::size_t pos_ = 2;  // forces a refill on first use
  double spare_ = 0.0;
  bool has_spare_ = false;
};

}  // namespace mcr
