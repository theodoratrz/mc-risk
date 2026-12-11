#include <gtest/gtest.h>

#include <algorithm>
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

TEST(LaneMoments, ValueKGoesToLaneKModLanes) {
  std::vector<double> xs;
  for (int i = 0; i < 1003; ++i) xs.push_back(std::sin(0.37 * i) * 10.0 + i * 0.01);
  constexpr std::size_t kL = mcr::LaneMoments::kLanes;
  mcr::Moments lanes[kL];
  for (std::size_t i = 0; i < xs.size(); ++i) lanes[i % kL].add(xs[i]);
  mcr::Moments expect;
  for (const auto& l : lanes) expect.merge(l);

  mcr::LaneMoments acc;
  acc.add(xs.data(), xs.size());
  const auto got = acc.total();
  EXPECT_EQ(got.count(), expect.count());
  EXPECT_EQ(got.mean(), expect.mean());
  EXPECT_EQ(got.variance(), expect.variance());
}

TEST(LaneMoments, IndependentOfHowValuesAreSplitIntoCalls) {
  std::vector<double> xs;
  for (int i = 0; i < 777; ++i) xs.push_back(std::cos(1.3 * i) + 0.001 * i);
  mcr::LaneMoments whole;
  whole.add(xs.data(), xs.size());
  for (std::size_t step : {1u, 3u, 8u, 13u, 16u, 100u}) {
    mcr::LaneMoments parts;
    for (std::size_t i = 0; i < xs.size(); i += step)
      parts.add(xs.data() + i, std::min(step, xs.size() - i));
    EXPECT_EQ(parts.total().mean(), whole.total().mean()) << step;
    EXPECT_EQ(parts.total().variance(), whole.total().variance()) << step;
  }
}

TEST(LaneMoments, AgreesWithSequentialWelfordToRounding) {
  std::vector<double> xs;
  for (int i = 0; i < 100'000; ++i) xs.push_back(100.0 + std::sin(0.01 * i));
  mcr::Moments seq;
  for (double x : xs) seq.add(x);
  mcr::LaneMoments lanes;
  lanes.add(xs.data(), xs.size());
  EXPECT_NEAR(lanes.total().mean(), seq.mean(), 1e-13 * seq.mean());
  EXPECT_NEAR(lanes.total().variance(), seq.variance(), 1e-9 * seq.variance());
}
