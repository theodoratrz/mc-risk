#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "mcr/philox.hpp"

using mcr::Philox4x32;
using mcr::PhiloxRng;

TEST(Philox, KnownAnswerVectors) {
  // Random123 reference vectors (also checked at compile time in the header).
  EXPECT_EQ(Philox4x32::generate({0, 0, 0, 0}, {0, 0}),
            (Philox4x32::Counter{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}));
}

TEST(Philox, DeterministicForSameSeedAndStream) {
  PhiloxRng a(123, 7), b(123, 7);
  for (int i = 0; i < 1000; ++i) ASSERT_EQ(a.next_u64(), b.next_u64());
}

TEST(Philox, DifferentStreamsDiffer) {
  PhiloxRng a(123, 0), b(123, 1);
  int same = 0;
  for (int i = 0; i < 1000; ++i) same += (a.next_u64() == b.next_u64());
  EXPECT_EQ(same, 0);
}

TEST(Philox, StreamIsIndependentOfEvaluationOrder) {
  // Stream 5 generated alone must equal stream 5 generated while interleaved
  // with stream 6. This is the property the parallel runner depends on.
  std::vector<double> alone;
  {
    PhiloxRng r(99, 5);
    for (int i = 0; i < 500; ++i) alone.push_back(r.normal());
  }
  PhiloxRng r5(99, 5), r6(99, 6);
  for (int i = 0; i < 500; ++i) {
    (void)r6.normal();
    ASSERT_EQ(r5.normal(), alone[static_cast<std::size_t>(i)]);
  }
}

TEST(Philox, UniformRange) {
  PhiloxRng r(1, 0);
  for (int i = 0; i < 100000; ++i) {
    const double u = r.uniform();
    ASSERT_GE(u, 0.0);
    ASSERT_LT(u, 1.0);
    const double v = r.uniform_open0();
    ASSERT_GT(v, 0.0);
    ASSERT_LE(v, 1.0);
  }
}

TEST(Philox, NormalMomentsMatchStandardNormal) {
  constexpr int n = 2'000'000;
  PhiloxRng r(2024, 0);
  double s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  for (int i = 0; i < n; ++i) {
    const double z = r.normal();
    s1 += z;
    s2 += z * z;
    s3 += z * z * z;
    s4 += z * z * z * z;
  }
  const double mean = s1 / n;
  const double var = s2 / n - mean * mean;
  const double skew = s3 / n;                  // mean ~ 0, so raw ~ central
  const double ex_kurt = s4 / n - 3.0;
  // Tolerances are ~5 standard errors of each estimator at n = 2e6.
  EXPECT_NEAR(mean, 0.0, 5.0 / std::sqrt(static_cast<double>(n)));
  EXPECT_NEAR(var, 1.0, 5.0 * std::sqrt(2.0 / n));
  EXPECT_NEAR(skew, 0.0, 5.0 * std::sqrt(6.0 / n));
  EXPECT_NEAR(ex_kurt, 0.0, 5.0 * std::sqrt(24.0 / n));
}

TEST(Philox, AdjacentStreamsUncorrelated) {
  constexpr int n = 1'000'000;
  PhiloxRng a(7, 100), b(7, 101);
  double sab = 0;
  for (int i = 0; i < n; ++i) sab += a.normal() * b.normal();
  EXPECT_NEAR(sab / n, 0.0, 5.0 / std::sqrt(static_cast<double>(n)));
}

TEST(Philox, BlocksMatchOneBlockAtATime) {
  // Streams crossing a 32-bit boundary, several block indices and seeds.
  constexpr std::size_t kN = 64;
  std::uint64_t lo[kN], hi[kN];
  for (std::uint64_t seed : {std::uint64_t{0}, std::uint64_t{42}, ~std::uint64_t{0}})
    for (std::uint64_t first : {std::uint64_t{0}, (std::uint64_t{1} << 32) - 30, std::uint64_t{1} << 50})
      for (std::uint64_t block : {std::uint64_t{0}, std::uint64_t{3}, std::uint64_t{1} << 33}) {
        mcr::philox_blocks<kN>(seed, first, block, lo, hi);
        for (std::size_t j = 0; j < kN; ++j) {
          const auto b = mcr::philox_block(seed, first + j, block);
          ASSERT_EQ(lo[j], b.lo) << seed << " " << first + j << " " << block;
          ASSERT_EQ(hi[j], b.hi) << seed << " " << first + j << " " << block;
        }
      }
}

TEST(Philox, RngUsesPhiloxBlockSequence) {
  mcr::PhiloxRng rng(17, 99);
  for (std::uint64_t block = 0; block < 4; ++block) {
    const auto b = mcr::philox_block(17, 99, block);
    EXPECT_EQ(rng.next_u64(), b.lo);
    EXPECT_EQ(rng.next_u64(), b.hi);
  }
}
