// mcr::math against <cmath>. libm is itself within 1 ulp of the true value on
// every platform CI uses, and so are these functions, so two ulps is the most
// they can legitimately differ by.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>

#include "mcr/fastmath.hpp"
#include "mcr/philox.hpp"

namespace {

// Distance in units in the last place between two finite doubles.
std::uint64_t ulps(double a, double b) {
  if (a == b) return 0;  // also +0 vs -0
  auto key = [](double x) {
    std::int64_t i;
    std::memcpy(&i, &x, sizeof i);
    return i < 0 ? std::numeric_limits<std::int64_t>::min() - i : i;
  };
  const std::int64_t d = key(a) - key(b);
  return d < 0 ? static_cast<std::uint64_t>(-d) : static_cast<std::uint64_t>(d);
}

constexpr std::uint64_t kSamples = 2'000'000;

double uniform(std::uint64_t i, std::uint64_t seed) {
  return mcr::to_unit(mcr::philox_block(seed, i, 0).lo);
}

}  // namespace

TEST(FastMath, LogWithinTwoUlpOfLibm) {
  std::uint64_t worst = 0;
  for (std::uint64_t i = 0; i < kSamples; ++i) {
    const auto b = mcr::philox_block(1, i, 0);
    // Uniforms as the kernels see them, and the same spread over 2^-1000 .. 2^23.
    const double u = mcr::to_unit_open0(b.lo);
    const double wide = std::ldexp(u, static_cast<int>(b.hi % 1024) - 1000);
    for (double x : {u, wide}) {
      const std::uint64_t e = ulps(mcr::math::log(x), std::log(x));
      worst = std::max(worst, e);
      ASSERT_LE(e, 2u) << "x = " << x;
    }
  }
  std::printf("  log: max %llu ulp from libm\n", static_cast<unsigned long long>(worst));
}

TEST(FastMath, LogExactPoints) {
  EXPECT_EQ(mcr::math::log(1.0), 0.0);
  EXPECT_EQ(mcr::math::log(0.5), std::log(0.5));
  EXPECT_EQ(mcr::math::log(0x1p-53), std::log(0x1p-53));  // smallest kernel input
  EXPECT_EQ(mcr::math::log(std::numeric_limits<double>::min()),
            std::log(std::numeric_limits<double>::min()));
}

TEST(FastMath, ExpWithinTwoUlpOfLibm) {
  std::uint64_t worst = 0;
  for (std::uint64_t i = 0; i < kSamples; ++i) {
    const double u = uniform(i, 2);
    // The GBM range (|x| of a few units) densely, and the whole finite range.
    for (double x : {(u - 0.5) * 8.0, -745.0 + u * (709.78 + 745.0)}) {
      const std::uint64_t e = ulps(mcr::math::exp(x), std::exp(x));
      worst = std::max(worst, e);
      ASSERT_LE(e, 2u) << "x = " << x;
    }
  }
  std::printf("  exp: max %llu ulp from libm\n", static_cast<unsigned long long>(worst));
}

TEST(FastMath, ExpEdgeCases) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(mcr::math::exp(0.0), 1.0);
  EXPECT_EQ(mcr::math::exp(-0.0), 1.0);
  EXPECT_EQ(mcr::math::exp(709.79), inf);
  EXPECT_EQ(mcr::math::exp(1e300), inf);
  EXPECT_EQ(mcr::math::exp(inf), inf);
  EXPECT_EQ(mcr::math::exp(-745.2), 0.0);
  EXPECT_EQ(mcr::math::exp(-1e300), 0.0);
  EXPECT_EQ(mcr::math::exp(-inf), 0.0);
  EXPECT_TRUE(std::isnan(mcr::math::exp(std::numeric_limits<double>::quiet_NaN())));
  // Largest finite result and the subnormal range.
  EXPECT_LE(ulps(mcr::math::exp(709.78), std::exp(709.78)), 1u);
  for (double x : {-708.0, -708.4, -720.0, -740.0, -745.0})
    EXPECT_LE(ulps(mcr::math::exp(x), std::exp(x)), 1u) << x;
}

TEST(FastMath, SinCosKernelWithinTwoUlp) {
  // Reference: the same exact reduction (q = round(4u), r = u - q/4), then libm
  // on 2 pi r, so only the polynomial kernels are being compared.
  std::uint64_t worst = 0;
  for (std::uint64_t i = 0; i < kSamples; ++i) {
    const double u = uniform(i, 3);
    const double q = std::nearbyint(4.0 * u);
    const double x = (u - 0.25 * q) * 6.28318530717958647693;
    const double s = std::sin(x), c = std::cos(x);
    const int quadrant = static_cast<int>(q) & 3;
    const double ref_sin[] = {s, c, -s, -c};
    const double ref_cos[] = {c, -s, -c, s};
    const auto got = mcr::math::sincos_2pi(u);
    const std::uint64_t es = ulps(got.sin, ref_sin[quadrant]);
    const std::uint64_t ec = ulps(got.cos, ref_cos[quadrant]);
    worst = std::max({worst, es, ec});
    ASSERT_LE(es, 2u) << "u = " << u;
    ASSERT_LE(ec, 2u) << "u = " << u;
  }
  std::printf("  sincos_2pi: max %llu ulp from libm kernels\n",
              static_cast<unsigned long long>(worst));
}

TEST(FastMath, SinCosCloseToLibmOnTheUnreducedAngle) {
  // libm's sin(2 pi u) rounds the angle first, so near multiples of pi its
  // relative error is large; compare absolutely instead.
  for (std::uint64_t i = 0; i < kSamples; ++i) {
    const double u = uniform(i, 4);
    const auto got = mcr::math::sincos_2pi(u);
    const double theta = 6.28318530717958647693 * u;
    ASSERT_NEAR(got.sin, std::sin(theta), 1e-15) << u;
    ASSERT_NEAR(got.cos, std::cos(theta), 1e-15) << u;
  }
}

TEST(FastMath, SinCosExactAtQuadrantsAndSymmetric) {
  const struct {
    double u, s, c;
  } exact[] = {{0.0, 0.0, 1.0}, {0.25, 1.0, 0.0}, {0.5, 0.0, -1.0}, {0.75, -1.0, 0.0}};
  for (const auto& e : exact) {
    const auto got = mcr::math::sincos_2pi(e.u);
    EXPECT_EQ(got.sin, e.s) << e.u;
    EXPECT_EQ(got.cos, e.c) << e.u;
  }
  for (std::uint64_t i = 0; i < 10'000; ++i) {
    const double u = uniform(i, 5);
    const auto a = mcr::math::sincos_2pi(u), b = mcr::math::sincos_2pi(-u);
    EXPECT_EQ(a.sin, -b.sin) << u;
    EXPECT_EQ(a.cos, b.cos) << u;
    EXPECT_NEAR(a.sin * a.sin + a.cos * a.cos, 1.0, 4e-16) << u;
  }
}
