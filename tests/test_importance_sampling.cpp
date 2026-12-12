// Mean-shift importance sampling for VaR and CVaR: the shifted kernel against a
// one-path reference, the weighted tail estimator against a full sort, and the
// estimates against exact closed forms and plain simulation.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/normal.hpp"
#include "mcr/philox.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

mcr::CorrelatedGbm four_assets() {
  mcr::Matrix rho(4, 4);
  for (std::size_t i = 0; i < 4; ++i)
    for (std::size_t j = 0; j < 4; ++j) rho(i, j) = i == j ? 1.0 : (i + j == 3 && i * j == 0 ? -0.1 : 0.35);
  return {{{100.0, 0.05, 0.2}, {50.0, 0.03, 0.35}, {80.0, 0.0, 0.25}, {120.0, 0.07, 0.15}},
          rho,
          5.0 / 252.0};
}

// Ten assets, a long/short book: the multi-asset case for accuracy.
struct Book {
  mcr::CorrelatedGbm model;
  mcr::Portfolio pf;
};
Book ten_asset_book() {
  constexpr std::size_t n = 10;
  std::vector<mcr::Asset> assets;
  mcr::Matrix rho(n, n);
  mcr::Portfolio pf;
  for (std::size_t i = 0; i < n; ++i) {
    assets.push_back({50.0 + 10.0 * static_cast<double>(i), 0.02 + 0.01 * static_cast<double>(i),
                      0.15 + 0.03 * static_cast<double>(i)});
    for (std::size_t j = 0; j < n; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
    pf.quantity.push_back(i % 3 == 2 ? -80.0 : 100.0);
  }
  return {mcr::CorrelatedGbm(std::move(assets), rho, 10.0 / 252.0), pf};
}

// The weighted VaR/CVaR definition, by sorting everything.
mcr::TailRisk reference_tail(std::span<const double> x, std::span<const double> w, double c) {
  std::vector<mcr::detail::WeightedValue> v;
  for (std::size_t i = 0; i < x.size(); ++i) v.push_back({x[i], w[i]});
  std::sort(v.begin(), v.end());
  const double n = static_cast<double>(x.size());
  const double target = n * (1.0 - c);
  const double slack = 4.0 * std::numeric_limits<double>::epsilon() * n;
  double cum = 0.0, wx = 0.0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (cum + v[i].w >= target - slack || i + 1 == v.size())
      return {c, i + 1, -v[i].x, -(wx + (target - cum) * v[i].x) / target};
    cum += v[i].w;
    wx += v[i].w * v[i].x;
  }
  return {};
}

void expect_matches_reference(std::span<const double> x, std::span<const double> w,
                              std::span<const double> conf, mcr::ThreadPool* pool) {
  const auto got = mcr::weighted_tail_risks(x, w, conf, pool);
  ASSERT_EQ(got.size(), conf.size());
  for (std::size_t k = 0; k < conf.size(); ++k) {
    const auto ref = reference_tail(x, w, conf[k]);
    EXPECT_EQ(got[k].confidence, conf[k]);
    EXPECT_EQ(got[k].tail_size, ref.tail_size) << conf[k];
    EXPECT_TRUE(same_bits(got[k].var, ref.var)) << conf[k] << ": " << got[k].var << " vs " << ref.var;
    EXPECT_NEAR(got[k].cvar, ref.cvar, 1e-12 * std::abs(ref.cvar)) << conf[k];
  }
}

struct Spread {
  double sum = 0.0, sum_sq = 0.0;
  int n = 0;
  void add(double x) {
    sum += x;
    sum_sq += x * x;
    ++n;
  }
  double mean() const { return sum / n; }
  double sd() const { return std::sqrt((sum_sq - n * mean() * mean()) / (n - 1)); }
};

}  // namespace

// ---------------------------------------------------------------- mean shift

TEST(MeanShift, MapsThetaToTheCorrelatedNormals) {
  const auto model = four_assets();
  const double theta[] = {-1.5, 0.25, 2.0, -0.75};
  const mcr::MeanShift ms(model, theta);
  const auto& l = model.cholesky_factor();
  double half = 0.0;
  for (std::size_t k = 0; k < 4; ++k) {
    double shift = 0.0, back = 0.0;
    for (std::size_t i = 0; i <= k; ++i) shift += l(k, i) * theta[i];
    for (std::size_t i = k; i < 4; ++i) back += l(i, k) * ms.tilt[i];  // (L^T tilt)_k = -theta_k
    EXPECT_NEAR(ms.shift[k], shift, 1e-14) << k;
    EXPECT_NEAR(back, -theta[k], 1e-14) << k;
    half += 0.5 * theta[k] * theta[k];
  }
  EXPECT_NEAR(ms.half_norm_sq, half, 1e-15);
}

TEST(MeanShift, PathsAndWeightsMatchTheOnePathReference) {
  // Path i draws z' = z + theta from Philox stream i and has weight
  // exp(-theta . z - |theta|^2 / 2).
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const double theta[] = {-1.5, 0.25, 2.0, -0.75};
  const mcr::MeanShift ms(model, theta);
  constexpr std::uint64_t kFirst = 33, kN = 500;
  std::vector<double> pnl(kN), weight(kN);
  mcr::simulate_pnl_shifted(model, pf, ms, 8, kFirst, kFirst + kN, pnl, weight);
  const auto& l = model.cholesky_factor();
  for (std::uint64_t p = 0; p < kN; ++p) {
    mcr::PhiloxRng rng(8, kFirst + p);
    double z[4], dot = 0.0, half = 0.0;
    for (std::size_t k = 0; k < 4; ++k) {
      z[k] = rng.normal();
      dot += theta[k] * z[k];
      half += 0.5 * theta[k] * theta[k];
      z[k] += theta[k];
    }
    double expected = 0.0;
    for (std::size_t k = 0; k < 4; ++k) {
      double w = 0.0;
      for (std::size_t i = 0; i <= k; ++i) w += l(k, i) * z[i];
      const mcr::Asset& a = model.assets()[k];
      const double s = a.spot * std::exp(mcr::gbm_drift_term(a.drift, a.vol, model.horizon()) +
                                         mcr::gbm_vol_term(a.vol, model.horizon()) * w);
      expected += pf.quantity[k] * (s - a.spot);
    }
    ASSERT_NEAR(pnl[p], expected, 1e-11 * 500.0) << p;
    ASSERT_NEAR(weight[p], std::exp(-dot - half), 1e-12 * std::exp(-dot - half)) << p;
  }
}

TEST(MeanShift, ZeroShiftIsThePlainSimulationWithUnitWeights) {
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const double zero[4] = {};
  constexpr std::uint64_t kN = 3000;
  std::vector<double> plain(kN), pnl(kN), weight(kN);
  mcr::simulate_pnl(model, pf, 4, 10, 10 + kN, plain);
  mcr::simulate_pnl_shifted(model, pf, mcr::MeanShift(model, zero), 4, 10, 10 + kN, pnl, weight);
  for (std::uint64_t i = 0; i < kN; ++i) {
    ASSERT_TRUE(same_bits(pnl[i], plain[i])) << i;
    ASSERT_EQ(weight[i], 1.0) << i;
  }
}

TEST(MeanShift, LossShiftPointsTowardLossesWithTheRequestedSize) {
  const mcr::Asset a{100.0, 0.05, 0.3};
  const mcr::CorrelatedGbm one({a}, mcr::Matrix::identity(1), 10.0 / 252.0);
  // One asset: long loses when z falls, short when it rises.
  EXPECT_DOUBLE_EQ(mcr::loss_shift(one, mcr::Portfolio{{5.0}}, 2.5).shift[0], -2.5);
  EXPECT_DOUBLE_EQ(mcr::loss_shift(one, mcr::Portfolio{{-5.0}}, 2.5).shift[0], 2.5);
  const auto none = mcr::loss_shift(one, mcr::Portfolio{{0.0}}, 2.5);
  EXPECT_EQ(none.shift[0], 0.0);
  EXPECT_EQ(none.half_norm_sq, 0.0);

  // Several assets: |theta| = sd, and moving along it lowers the linearised P&L
  // at the full rate |v| (theta is anti-parallel to the gradient v).
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const auto ms = mcr::loss_shift(model, pf, 3.0);
  EXPECT_NEAR(ms.half_norm_sq, 4.5, 1e-13);
  double slope = 0.0, gradient_sq = 0.0;  // d P&L along shift / |shift|, and |v|^2
  std::vector<double> a_k(4);
  for (std::size_t k = 0; k < 4; ++k) {
    const mcr::Asset& s = model.assets()[k];
    a_k[k] = pf.quantity[k] * s.spot * mcr::math::exp(mcr::gbm_drift_term(s.drift, s.vol, model.horizon())) *
             mcr::gbm_vol_term(s.vol, model.horizon());
    slope += a_k[k] * ms.shift[k] / 3.0;  // a . (L theta) / |theta|
  }
  const auto& l = model.cholesky_factor();
  for (std::size_t i = 0; i < 4; ++i) {
    double v = 0.0;
    for (std::size_t k = i; k < 4; ++k) v += l(k, i) * a_k[k];
    gradient_sq += v * v;
  }
  EXPECT_NEAR(slope, -std::sqrt(gradient_sq), 1e-12 * std::sqrt(gradient_sq));
}

TEST(MeanShift, WeightedAveragesAreUnbiased) {
  // E[W] = 1 and E[W P&L] = E[P&L] under a moderate shift, within 4 SE.
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const auto ms = mcr::loss_shift(model, pf, 1.0);
  constexpr std::uint64_t kN = 1'000'000;
  std::vector<double> pnl(kN), weight(kN);
  mcr::simulate_pnl_shifted(model, pf, ms, 12, 0, kN, pnl, weight);
  mcr::Moments w, wx;
  for (std::uint64_t i = 0; i < kN; ++i) {
    w.add(weight[i]);
    wx.add(weight[i] * pnl[i]);
  }
  EXPECT_NEAR(w.mean(), 1.0, 4.0 * w.std_error());
  EXPECT_NEAR(wx.mean(), mcr::analytic::pnl_mean(model.assets(), pf, model.horizon()),
              4.0 * wx.std_error());
}

TEST(MeanShift, RejectsBadInput) {
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const double three[] = {1.0, 2.0, 3.0};
  const double inf[] = {1.0, std::numeric_limits<double>::infinity(), 0.0, 0.0};
  EXPECT_THROW(mcr::MeanShift(model, three), std::invalid_argument);
  EXPECT_THROW(mcr::MeanShift(model, inf), std::invalid_argument);
  EXPECT_THROW((void)mcr::loss_shift(model, mcr::Portfolio{{1.0}}, 2.0), std::invalid_argument);
  EXPECT_THROW((void)mcr::loss_shift(model, pf, std::nan("")), std::invalid_argument);
  const auto ms = mcr::loss_shift(model, pf, 2.0);
  std::vector<double> a(10), b(9);
  EXPECT_THROW(mcr::simulate_pnl_shifted(model, pf, ms, 1, 0, 10, a, b), std::invalid_argument);
  EXPECT_THROW(mcr::simulate_pnl_shifted(model, pf, ms, 1, 0, 9, a, a), std::invalid_argument);
  EXPECT_THROW(mcr::simulate_pnl_shifted(model, pf, mcr::MeanShift{}, 1, 0, 10, a, a),
               std::invalid_argument);
}

// ---------------------------------------------------------------- weighted tail

TEST(WeightedTail, HandComputedExample) {
  // n = 4, so F jumps by w / 4. At 75% the tail holds mass 1: all of -10's 0.5
  // and half of -5's 1.0. At 50% it holds mass 2: -10, -5 and 0.5 of 0's 2.0.
  const double x[] = {0.0, 5.0, -5.0, -10.0};
  const double w[] = {2.0, 1.5, 1.0, 0.5};
  const double conf[] = {0.75, 0.5};
  const auto t = mcr::weighted_tail_risks(x, w, conf);
  EXPECT_EQ(t[0].tail_size, 2u);
  EXPECT_EQ(t[0].var, 5.0);
  EXPECT_EQ(t[0].cvar, 7.5);
  EXPECT_EQ(t[1].tail_size, 3u);
  EXPECT_EQ(t[1].var, -0.0);
  EXPECT_EQ(t[1].cvar, 5.0);
}

TEST(WeightedTail, UnitWeightsGiveTheUnweightedVar) {
  const mcr::CorrelatedGbm model({{100.0, 0.05, 0.3}}, mcr::Matrix::identity(1), 10.0 / 252.0);
  const double conf[] = {0.9, 0.99, 0.999};
  for (std::uint64_t n : {std::uint64_t{1000}, std::uint64_t{400'000}}) {
    std::vector<double> pnl(n);
    mcr::simulate_pnl(model, mcr::Portfolio{{-50.0}}, 5, 0, n, pnl);
    const std::vector<double> ones(n, 1.0);
    const auto got = mcr::weighted_tail_risks(pnl, ones, conf);
    for (std::size_t k = 0; k < 3; ++k) {
      auto copy = pnl;
      const auto plain = mcr::tail_risk(copy, conf[k]);
      EXPECT_EQ(got[k].tail_size, plain.tail_size) << n << " " << conf[k];
      EXPECT_TRUE(same_bits(got[k].var, plain.var)) << n << " " << conf[k];
      EXPECT_NEAR(got[k].cvar, plain.cvar, 1e-12 * plain.cvar) << n << " " << conf[k];
    }
  }
}

TEST(WeightedTail, MatchesAFullSortWithAndWithoutAPool) {
  // Importance-sampled values, confidences near and far from the shift's.
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const auto ms = mcr::loss_shift(model, pf, mcr::norm_inv(0.999));
  const double conf[] = {0.8, 0.95, 0.99, 0.999, 0.9999};
  mcr::ThreadPool pool(4);
  for (std::uint64_t n : {std::uint64_t{5000}, std::uint64_t{600'000}}) {
    std::vector<double> pnl(n), weight(n);
    mcr::simulate_pnl_shifted(model, pf, ms, 21, 0, n, pnl, weight);
    expect_matches_reference(pnl, weight, conf, nullptr);
    expect_matches_reference(pnl, weight, conf, &pool);
  }
}

TEST(WeightedTail, FallsBackToTheWholeSampleWhenTheBracketMisses) {
  // Every value in the sample blocks (all the fixed sample sees) is a large
  // gain, so the bracket lands far above the real VaR and the estimator must
  // notice.
  constexpr std::uint64_t kN = 1 << 18;
  std::mt19937_64 gen(3);
  std::normal_distribution<double> normal;
  std::vector<double> x(kN), w(kN);
  for (std::uint64_t i = 0; i < kN; ++i) {
    x[i] = normal(gen);
    w[i] = std::exp(0.3 * normal(gen));
  }
  auto plant = [&](double base, double sign) {
    for (std::uint64_t b = 0; b < mcr::detail::kSampleBlocks; ++b)
      for (std::uint64_t i = mcr::detail::sample_start(b, kN), e = i + mcr::kBatch; i < e; ++i)
        x[i] = sign * (base + static_cast<double>(i));
  };
  plant(1e6, 1.0);
  const double conf[] = {0.5, 0.99};
  expect_matches_reference(x, w, conf, nullptr);
  // And the other way: the sample sees only large losses.
  plant(1e6, -1.0);
  const double deep[] = {0.9};
  expect_matches_reference(x, w, deep, nullptr);
}

TEST(WeightedTail, RejectsBadInput) {
  const std::vector<double> x(10, 1.0), w(9, 1.0), none;
  const double ok[] = {0.99};
  const double bad[] = {1.0};
  EXPECT_THROW((void)mcr::weighted_tail_risks(none, none, ok), std::invalid_argument);
  EXPECT_THROW((void)mcr::weighted_tail_risks(x, w, ok), std::invalid_argument);
  EXPECT_THROW((void)mcr::weighted_tail_risks(x, x, bad), std::invalid_argument);
}

// ---------------------------------------------------------------- risk report

TEST(ImportanceSampling, MatchesClosedFormDeepInTheTail) {
  // 200k paths: about 0.06% relative standard deviation at these levels
  // (measured), checked to 0.4%. Plain sampling at 99.99% would be off by ~1.5%.
  const mcr::Asset a{100.0, 0.08, 0.30};
  const double h = 10.0 / 252.0;
  const mcr::CorrelatedGbm model({a}, mcr::Matrix::identity(1), h);
  for (double q : {100.0, -100.0}) {
    const double conf[] = {0.99, 0.999, 0.9999};
    for (double c : conf) {
      mcr::RiskOptions opt;
      opt.importance_sampling = true;
      const double one[] = {c};
      const auto r = mcr::simulate_risk(model, mcr::Portfolio{{q}}, 200'000, 30, one, nullptr, opt);
      const auto exact = mcr::analytic::single_asset_tail_risk(a, q, h, c);
      EXPECT_NEAR(r.tails[0].var, exact.var, 4e-3 * exact.var) << q << " " << c;
      EXPECT_NEAR(r.tails[0].cvar, exact.cvar, 4e-3 * exact.cvar) << q << " " << c;
    }
  }
}

TEST(ImportanceSampling, ShrinksTheTailErrorMuchMoreThanPlainSampling) {
  // 200 independent runs of 20000 paths at 99.9%, plain and importance-sampled.
  // Measured: VaR spread 15x and CVaR spread 35x smaller.
  const mcr::Asset a{100.0, 0.08, 0.30};
  const double h = 10.0 / 252.0;
  const mcr::CorrelatedGbm model({a}, mcr::Matrix::identity(1), h);
  const mcr::Portfolio pf{{100.0}};
  const double conf[] = {0.999};
  const auto exact = mcr::analytic::single_asset_tail_risk(a, 100.0, h, 0.999);
  constexpr int kRuns = 200;
  Spread var[2], cvar[2];
  for (int is = 0; is < 2; ++is)
    for (int k = 0; k < kRuns; ++k) {
      mcr::RiskOptions opt;
      opt.importance_sampling = is == 1;
      const auto r = mcr::simulate_risk(model, pf, 20'000, 900 + static_cast<std::uint64_t>(k),
                                        conf, nullptr, opt);
      var[is].add(r.tails[0].var);
      cvar[is].add(r.tails[0].cvar);
    }
  EXPECT_GT(var[0].sd() / var[1].sd(), 8.0);
  EXPECT_GT(cvar[0].sd() / cvar[1].sd(), 15.0);
  EXPECT_NEAR(var[1].mean(), exact.var, 4.0 * var[1].sd() / std::sqrt(kRuns));
  EXPECT_NEAR(cvar[1].mean(), exact.cvar, 4.0 * cvar[1].sd() / std::sqrt(kRuns));
}

TEST(ImportanceSampling, TenAssetBookMatchesALargePlainRun) {
  // Plain sampling with 16M paths against importance sampling with 2M, every
  // confidence from one shift (the deepest's). Tolerances are about 5 combined
  // standard deviations, measured from replications.
  const auto book = ten_asset_book();
  const double conf[] = {0.95, 0.99, 0.999};
  const double tol_var[] = {12.0, 12.0, 25.0};
  mcr::ThreadPool pool(4);
  const auto plain = mcr::simulate_risk(book.model, book.pf, 16'000'000, 1, conf, &pool);
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  const auto is = mcr::simulate_risk(book.model, book.pf, 2'000'000, 2, conf, &pool, opt);
  for (std::size_t k = 0; k < 3; ++k) {
    EXPECT_NEAR(is.tails[k].var, plain.tails[k].var, tol_var[k]) << conf[k];
    EXPECT_NEAR(is.tails[k].cvar, plain.tails[k].cvar, tol_var[k]) << conf[k];
  }
}

TEST(ImportanceSampling, ZeroShiftReproducesThePlainReport) {
  const auto book = ten_asset_book();
  const double conf[] = {0.99, 0.999};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  opt.importance_shift = 0.0;
  const auto plain = mcr::simulate_risk(book.model, book.pf, 300'000, 6, conf);
  const auto is = mcr::simulate_risk(book.model, book.pf, 300'000, 6, conf, nullptr, opt);
  for (std::size_t k = 0; k < 2; ++k) {
    EXPECT_EQ(is.tails[k].tail_size, plain.tails[k].tail_size);
    EXPECT_TRUE(same_bits(is.tails[k].var, plain.tails[k].var));
    EXPECT_NEAR(is.tails[k].cvar, plain.tails[k].cvar, 1e-12 * plain.tails[k].cvar);
  }
}

TEST(ImportanceSampling, LeavesTheMomentsEmptyAndRejectsAntithetic) {
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const double conf[] = {0.99};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  const auto r = mcr::simulate_risk(model, pf, 1000, 1, conf, nullptr, opt);
  EXPECT_EQ(r.pnl.count(), 0u);
  EXPECT_TRUE(std::isnan(r.mean_std_error));
  ASSERT_EQ(r.tails.size(), 1u);
  opt.antithetic = true;
  EXPECT_THROW((void)mcr::simulate_risk(model, pf, 1000, 1, conf, nullptr, opt),
               std::invalid_argument);
}

// ---------------------------------------------------------------- shift mixture

namespace {

mcr::Matrix equicorrelation(std::size_t n, double r) {
  mcr::Matrix m(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) m(i, j) = i == j ? 1.0 : r;
  return m;
}

// Short four uncorrelated high-vol assets for a year: losses come from any one
// of them jumping, so the loss region has four nearest points.
Book short_basket() {
  return {mcr::CorrelatedGbm(std::vector<mcr::Asset>(4, {100.0, 0.05, 0.6}),
                             equicorrelation(4, 0.0), 1.0),
          mcr::Portfolio{{-1.0, -1.0, -1.0, -1.0}}};
}

}  // namespace

TEST(ShiftMixture, NormalisesWeightsPicksByCumulativeProbabilityAndValidates) {
  const auto model = four_assets();
  const double t1[] = {1.0, 0.0, 0.0, 0.0}, t2[] = {0.0, -1.0, 0.0, 0.5};
  const mcr::ShiftMixture mix({mcr::MeanShift(model, t1), mcr::MeanShift(model, t2)}, {1.0, 3.0});
  EXPECT_DOUBLE_EQ(mix.probabilities()[0], 0.25);
  EXPECT_DOUBLE_EQ(mix.probabilities()[1], 0.75);
  EXPECT_EQ(mix.pick(0.0), 0u);
  EXPECT_EQ(mix.pick(0.2499), 0u);
  EXPECT_EQ(mix.pick(0.25), 1u);
  EXPECT_EQ(mix.pick(std::nextafter(1.0, 0.0)), 1u);

  const mcr::MeanShift one(model, t1);
  EXPECT_THROW(mcr::ShiftMixture({}, {}), std::invalid_argument);
  EXPECT_THROW(mcr::ShiftMixture({one, one}, {1.0}), std::invalid_argument);
  EXPECT_THROW(mcr::ShiftMixture({one, one}, {1.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(mcr::ShiftMixture({one}, {std::nan("")}), std::invalid_argument);
  EXPECT_THROW(mcr::ShiftMixture(std::vector<mcr::MeanShift>(65, one), std::vector<double>(65, 1.0)),
               std::invalid_argument);
  const mcr::CorrelatedGbm two({{100.0, 0.0, 0.2}, {100.0, 0.0, 0.2}}, mcr::Matrix::identity(2), 1.0);
  const double t3[] = {1.0, 1.0};
  EXPECT_THROW(mcr::ShiftMixture({one, mcr::MeanShift(two, t3)}, {1.0, 1.0}), std::invalid_argument);
}

TEST(ShiftMixture, OneComponentIsTheSingleShift) {
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const auto ms = mcr::loss_shift(model, pf, 2.5);
  constexpr std::uint64_t kN = 2000;
  std::vector<double> a(kN), wa(kN), b(kN), wb(kN);
  mcr::simulate_pnl_shifted(model, pf, ms, 3, 5, 5 + kN, a, wa);
  mcr::simulate_pnl_shifted(model, pf, mcr::ShiftMixture({ms}, {7.0}), 3, 5, 5 + kN, b, wb);
  for (std::uint64_t i = 0; i < kN; ++i) {
    ASSERT_TRUE(same_bits(a[i], b[i])) << i;
    ASSERT_TRUE(same_bits(wa[i], wb[i])) << i;
  }
}

TEST(ShiftMixture, PathsAndWeightsMatchTheBalanceHeuristic) {
  // Each path is the one-path reference for z + theta_c for some component c,
  // with weight 1 / sum_k p_k exp(theta_k . z' - |theta_k|^2 / 2); components
  // are drawn in proportion to their probabilities.
  const auto model = four_assets();
  const mcr::Portfolio pf{{1.0, -2.0, 3.0, 0.5}};
  const std::vector<std::vector<double>> thetas = {
      {-2.0, 0.5, 0.0, 0.0}, {0.0, 0.0, 2.5, -1.0}, {1.0, 1.0, 1.0, 1.0}};
  const std::vector<double> probs = {0.5, 0.3, 0.2};
  std::vector<mcr::MeanShift> comps;
  for (const auto& t : thetas) comps.emplace_back(model, t);
  const mcr::ShiftMixture mix(comps, probs);
  constexpr std::uint64_t kN = 3000;
  std::vector<double> pnl(kN), weight(kN);
  mcr::simulate_pnl_shifted(model, pf, mix, 17, 0, kN, pnl, weight);
  const auto& l = model.cholesky_factor();
  std::size_t counts[3] = {};
  for (std::uint64_t p = 0; p < kN; ++p) {
    mcr::PhiloxRng rng(17, p);
    double z[4];
    for (double& v : z) v = rng.normal();
    std::size_t matched = 3;
    double expected_weight = 0.0;
    for (std::size_t c = 0; c < 3 && matched == 3; ++c) {
      double zc[4], expected = 0.0;
      for (std::size_t k = 0; k < 4; ++k) zc[k] = z[k] + thetas[c][k];
      for (std::size_t k = 0; k < 4; ++k) {
        double w = 0.0;
        for (std::size_t i = 0; i <= k; ++i) w += l(k, i) * zc[i];
        const mcr::Asset& a = model.assets()[k];
        expected += pf.quantity[k] * (a.spot * std::exp(mcr::gbm_drift_term(a.drift, a.vol, model.horizon()) +
                                                         mcr::gbm_vol_term(a.vol, model.horizon()) * w) -
                                      a.spot);
      }
      if (std::abs(pnl[p] - expected) > 1e-9 * 500.0) continue;
      matched = c;
      double density = 0.0;
      for (std::size_t k = 0; k < 3; ++k) {
        double dot = 0.0, half = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
          dot += thetas[k][i] * zc[i];
          half += 0.5 * thetas[k][i] * thetas[k][i];
        }
        density += probs[k] * std::exp(dot - half);
      }
      expected_weight = 1.0 / density;
    }
    ASSERT_LT(matched, 3u) << p;
    ++counts[matched];
    ASSERT_NEAR(weight[p], expected_weight, 1e-11 * expected_weight) << p;
  }
  for (std::size_t c = 0; c < 3; ++c) {
    const double expect = probs[c] * kN;
    EXPECT_NEAR(static_cast<double>(counts[c]), expect, 5.0 * std::sqrt(expect)) << c;
  }
}

TEST(ShiftMixture, WeightedAveragesAreUnbiased) {
  const auto book = short_basket();
  const auto mix = mcr::fit_shift_mixture(book.model, book.pf, 0.999, 1);
  ASSERT_GT(mix.size(), 1u);
  constexpr std::uint64_t kN = 1'000'000;
  std::vector<double> pnl(kN), weight(kN);
  mcr::simulate_pnl_shifted(book.model, book.pf, mix, 12, 0, kN, pnl, weight);
  mcr::Moments w, wx;
  for (std::uint64_t i = 0; i < kN; ++i) {
    w.add(weight[i]);
    wx.add(weight[i] * pnl[i]);
  }
  EXPECT_NEAR(w.mean(), 1.0, 4.0 * w.std_error());
  EXPECT_NEAR(wx.mean(), mcr::analytic::pnl_mean(book.model.assets(), book.pf, book.model.horizon()),
              4.0 * wx.std_error());
}

TEST(DesignPoints, OneAssetHasTheExactQuantileAsItsOnlyPoint) {
  // At the exact VaR as the level, the nearest loss is z = -+Phi^-1(alpha).
  const mcr::Asset a{100.0, 0.08, 0.30};
  const double h = 10.0 / 252.0;
  const mcr::CorrelatedGbm model({a}, mcr::Matrix::identity(1), h);
  for (double q : {100.0, -100.0}) {
    const double level = mcr::analytic::single_asset_tail_risk(a, q, h, 0.999).var;
    const auto points = mcr::loss_design_points(model, mcr::Portfolio{{q}}, level);
    ASSERT_EQ(points.size(), 1u) << q;
    EXPECT_NEAR(points[0][0], (q > 0 ? -1.0 : 1.0) * mcr::norm_inv(0.999), 1e-9) << q;
  }
  EXPECT_TRUE(mcr::loss_design_points(model, mcr::Portfolio{{1.0}}, 0.0).empty());
  EXPECT_TRUE(mcr::loss_design_points(model, mcr::Portfolio{{1.0}}, 1e6).empty());  // beyond 12 sd
}

TEST(DesignPoints, ShortBasketHasOnePointPerAssetOnTheSurface) {
  const auto book = short_basket();
  const double level = 700.0;
  const auto points = mcr::loss_design_points(book.model, book.pf, level);
  ASSERT_GE(points.size(), 4u);
  const mcr::detail::PnlSurface g(book.model, book.pf);
  std::vector<double> grad(4);
  // The four nearest are the four assets' own jumps, mirror images of each
  // other (equal distance, each along one axis mostly).
  std::vector<bool> seen(4, false);
  double beta0 = 0.0;
  for (double v : points[0]) beta0 += v * v;
  for (std::size_t p = 0; p < 4; ++p) {
    double beta = 0.0;
    std::size_t axis = 0;
    for (std::size_t k = 0; k < 4; ++k) {
      beta += points[p][k] * points[p][k];
      if (std::abs(points[p][k]) > std::abs(points[p][axis])) axis = k;
    }
    EXPECT_NEAR(beta, beta0, 1e-9 * beta0) << p;
    EXPECT_GT(points[p][axis], 0.8 * std::sqrt(beta)) << p;
    EXPECT_FALSE(seen[axis]) << p;
    seen[axis] = true;
    EXPECT_NEAR(g(points[p], grad), -level, 1e-9 * level) << p;
  }
}

TEST(ShiftMixture, ShortBasketMatchesALargePlainRun) {
  // Tolerances are about 5 combined standard deviations, measured.
  const auto book = short_basket();
  const double conf[] = {0.99, 0.999};
  mcr::ThreadPool pool(4);
  const auto plain = mcr::simulate_risk(book.model, book.pf, 16'000'000, 1, conf, &pool);
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  opt.shift_mixture = true;
  const auto mix = mcr::simulate_risk(book.model, book.pf, 2'000'000, 2, conf, &pool, opt);
  EXPECT_GE(mix.shift_components, 5u);
  const double tol_var[] = {2.5, 5.0}, tol_cvar[] = {3.5, 7.5};
  for (std::size_t k = 0; k < 2; ++k) {
    EXPECT_NEAR(mix.tails[k].var, plain.tails[k].var, tol_var[k]) << conf[k];
    EXPECT_NEAR(mix.tails[k].cvar, plain.tails[k].cvar, tol_cvar[k]) << conf[k];
  }
}

TEST(ShiftMixture, BeatsTheSingleShiftWhenLossesComeFromSeveralDirections) {
  // 100 runs of 20000 paths at 99.9%. Measured: single shift 4x less VaR
  // variance than plain, mixture about 200x.
  const auto book = short_basket();
  const double conf[] = {0.999};
  constexpr int kRuns = 100;
  Spread var[2];
  for (int mixed = 0; mixed < 2; ++mixed)
    for (int k = 0; k < kRuns; ++k) {
      mcr::RiskOptions opt;
      opt.importance_sampling = true;
      opt.shift_mixture = mixed == 1;
      const auto r = mcr::simulate_risk(book.model, book.pf, 20'000,
                                        400 + static_cast<std::uint64_t>(k), conf, nullptr, opt);
      var[mixed].add(r.tails[0].var);
    }
  EXPECT_GT(var[0].sd() / var[1].sd(), 4.0);  // measured about 7
}

TEST(ShiftMixture, DefensiveComponentBoundsTheWeights) {
  // Component 0 is unshifted with probability fit.defensive, so W <= 1 / 0.1.
  const auto book = short_basket();
  const auto mix = mcr::fit_shift_mixture(book.model, book.pf, 0.999, 5);
  ASSERT_GE(mix.size(), 5u);  // defensive + four asset jumps (+ the gradient's point)
  EXPECT_DOUBLE_EQ(mix.probabilities()[0], 0.1);
  for (double v : mix.components()[0].shift) EXPECT_EQ(v, 0.0);
  constexpr std::uint64_t kN = 200'000;
  std::vector<double> pnl(kN), weight(kN);
  mcr::simulate_pnl_shifted(book.model, book.pf, mix, 8, 0, kN, pnl, weight);
  EXPECT_LE(*std::max_element(weight.begin(), weight.end()), 10.0 * (1.0 + 1e-12));

  mcr::MixtureFit none;
  none.defensive = 0.0;
  const auto bare = mcr::fit_shift_mixture(book.model, book.pf, 0.999, 5, nullptr, none);
  EXPECT_EQ(bare.size(), mix.size() - 1);
  mcr::MixtureFit bad;
  bad.defensive = 1.0;
  EXPECT_THROW((void)mcr::fit_shift_mixture(book.model, book.pf, 0.999, 5, nullptr, bad),
               std::invalid_argument);
}

TEST(ShiftMixture, LongOnlyBookNeedsOneComponentAndRejectsAnExplicitShift) {
  const mcr::Asset a{100.0, 0.08, 0.30};
  const mcr::CorrelatedGbm model({a}, mcr::Matrix::identity(1), 10.0 / 252.0);
  const mcr::Portfolio pf{{100.0}};
  const double conf[] = {0.99};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  opt.shift_mixture = true;
  const auto r = mcr::simulate_risk(model, pf, 200'000, 3, conf, nullptr, opt);
  EXPECT_EQ(r.shift_components, 2u);  // the defensive one and one shift
  const auto exact = mcr::analytic::single_asset_tail_risk(a, 100.0, 10.0 / 252.0, 0.99);
  EXPECT_NEAR(r.tails[0].var, exact.var, 4e-3 * exact.var);
  opt.importance_shift = 2.0;
  EXPECT_THROW((void)mcr::simulate_risk(model, pf, 1000, 3, conf, nullptr, opt),
               std::invalid_argument);
  EXPECT_THROW((void)mcr::fit_shift_mixture(model, pf, 1.0, 1), std::invalid_argument);
}
