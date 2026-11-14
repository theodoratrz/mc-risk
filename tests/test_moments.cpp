#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "mcr/moments.hpp"
#include "mcr/philox.hpp"

TEST(Moments, MatchesTwoPassFormulas) {
  mcr::PhiloxRng r(3, 0);
  std::vector<double> xs;
  mcr::Moments m;
  for (int i = 0; i < 10000; ++i) {
    const double x = 3.0 + 2.0 * r.normal();
    xs.push_back(x);
    m.add(x);
  }
  double mean = 0;
  for (double x : xs) mean += x;
  mean /= static_cast<double>(xs.size());
  double ss = 0;
  for (double x : xs) ss += (x - mean) * (x - mean);
  const double var = ss / static_cast<double>(xs.size() - 1);
  EXPECT_NEAR(m.mean(), mean, 1e-12);
  EXPECT_NEAR(m.variance(), var, 1e-9);
}

TEST(Moments, MergeEqualsSequential) {
  mcr::PhiloxRng r(4, 0);
  mcr::Moments all, a, b, c;
  for (int i = 0; i < 9000; ++i) {
    const double x = r.normal();
    all.add(x);
    (i < 2000 ? a : i < 5000 ? b : c).add(x);
  }
  mcr::Moments merged;
  merged.merge(a);
  merged.merge(b);
  merged.merge(c);
  EXPECT_EQ(merged.count(), all.count());
  EXPECT_NEAR(merged.mean(), all.mean(), 1e-12);
  EXPECT_NEAR(merged.variance(), all.variance(), 1e-12);
}

TEST(Moments, MergeWithEmptyIsIdentity) {
  mcr::Moments m, empty;
  m.add(1.0);
  m.add(3.0);
  m.merge(empty);
  EXPECT_EQ(m.count(), 2u);
  EXPECT_DOUBLE_EQ(m.mean(), 2.0);
  empty.merge(m);
  EXPECT_EQ(empty.count(), 2u);
  EXPECT_DOUBLE_EQ(empty.mean(), 2.0);
}
