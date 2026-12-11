#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/parallel.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

void expect_same_tail(const mcr::TailRisk& a, const mcr::TailRisk& b) {
  EXPECT_EQ(a.tail_size, b.tail_size);
  EXPECT_TRUE(same_bits(a.var, b.var)) << a.var << " vs " << b.var;
  EXPECT_TRUE(same_bits(a.cvar, b.cvar)) << a.cvar << " vs " << b.cvar;
}

std::vector<double> one_asset_pnl(const mcr::Asset& a, double quantity, double horizon,
                                  std::uint64_t n, std::uint64_t seed) {
  const mcr::CorrelatedGbm model({a}, mcr::Matrix::identity(1), horizon);
  std::vector<double> pnl(n);
  mcr::simulate_pnl(model, mcr::Portfolio{{quantity}}, seed, 0, n, pnl);
  return pnl;
}

}  // namespace

// ---------------------------------------------------------------- tail size

TEST(TailSize, CommonDecimalConfidencesAreExact) {
  // Each of these is off by one with a plain ceil(n * (1 - alpha)).
  EXPECT_EQ(mcr::tail_size(1'000'000, 0.99), 10'000u);
  EXPECT_EQ(mcr::tail_size(1'000'000, 0.95), 50'000u);
  EXPECT_EQ(mcr::tail_size(1'000'000, 0.975), 25'000u);
  EXPECT_EQ(mcr::tail_size(1'000, 0.975), 25u);
  EXPECT_EQ(mcr::tail_size(100, 0.95), 5u);
  EXPECT_EQ(mcr::tail_size(100, 0.99), 1u);
  EXPECT_EQ(mcr::tail_size(100'000'000, 0.99), 1'000'000u);
}

TEST(TailSize, FractionalTailsRoundUpAndClamp) {
  EXPECT_EQ(mcr::tail_size(1'001, 0.99), 11u);  // 10.01
  EXPECT_EQ(mcr::tail_size(999, 0.99), 10u);    // 9.99
  EXPECT_EQ(mcr::tail_size(10, 0.99), 1u);      // 0.1
  EXPECT_EQ(mcr::tail_size(1, 0.5), 1u);
  EXPECT_EQ(mcr::tail_size(7, 1e-12), 7u);      // whole sample
}

TEST(TailSize, MatchesExactIntegerArithmetic) {
  // alpha = k / 10^d exactly; m = ceil(n (10^d - k) / 10^d) in integers.
  struct Level {
    double alpha;
    std::uint64_t k, scale;
  };
  const Level levels[] = {{0.9, 9, 10},         {0.95, 95, 100},      {0.975, 975, 1000},
                          {0.99, 99, 100},      {0.995, 995, 1000},   {0.999, 999, 1000},
                          {0.9995, 9995, 10000}, {0.9999, 9999, 10000}};
  std::vector<std::uint64_t> ns;
  for (std::uint64_t n = 1; n <= 5000; ++n) ns.push_back(n);
  for (std::uint64_t n = 10; n <= 10'000'000'000ull; n *= 10) {
    ns.push_back(n - 1);
    ns.push_back(n);
    ns.push_back(n + 1);
  }
  for (const Level& l : levels)
    for (std::uint64_t n : ns) {
      const std::uint64_t num = n * (l.scale - l.k);
      const std::uint64_t exact = std::max<std::uint64_t>(1, (num + l.scale - 1) / l.scale);
      ASSERT_EQ(mcr::tail_size(n, l.alpha), exact) << "n=" << n << " alpha=" << l.alpha;
    }
}

TEST(TailSize, RejectsBadInput) {
  EXPECT_THROW((void)mcr::tail_size(0, 0.99), std::invalid_argument);
  EXPECT_THROW((void)mcr::tail_size(10, 0.0), std::invalid_argument);
  EXPECT_THROW((void)mcr::tail_size(10, 1.0), std::invalid_argument);
  EXPECT_THROW((void)mcr::tail_size(10, std::nan("")), std::invalid_argument);
}

// ---------------------------------------------------------------- tail risk

TEST(TailRisk, HandComputedExample) {
  // P&L of 10 paths; at 80% the tail is the 2 worst: -9 and -7.
  std::vector<double> pnl{3.0, -7.0, 1.0, 0.5, -9.0, 2.0, -1.0, 4.0, -2.0, 6.0};
  const auto t = mcr::tail_risk(pnl, 0.8);
  EXPECT_EQ(t.tail_size, 2u);
  EXPECT_EQ(t.var, 7.0);
  EXPECT_EQ(t.cvar, 8.0);
  EXPECT_EQ(pnl[0], -9.0);  // tail left sorted worst first
  EXPECT_EQ(pnl[1], -7.0);
}

TEST(TailRisk, RepeatedCallsOnTheSameBufferAreBitIdentical) {
  auto pnl = one_asset_pnl({100.0, 0.05, 0.3}, 50.0, 10.0 / 252.0, 200'000, 9);
  const auto first = mcr::tail_risk(pnl, 0.99);
  (void)mcr::tail_risk(pnl, 0.95);  // reorders the buffer again
  const auto again = mcr::tail_risk(pnl, 0.99);
  expect_same_tail(first, again);
}

TEST(TailRisk, IndependentOfInputOrder) {
  const auto base = one_asset_pnl({100.0, 0.05, 0.3}, -50.0, 10.0 / 252.0, 200'000, 10);
  for (double alpha : {0.9, 0.99, 0.999}) {
    auto in_path_order = base;
    auto shuffled = base;
    std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937_64{123});
    auto reversed = base;
    std::reverse(reversed.begin(), reversed.end());
    const auto ref = mcr::tail_risk(in_path_order, alpha);
    expect_same_tail(ref, mcr::tail_risk(shuffled, alpha));
    expect_same_tail(ref, mcr::tail_risk(reversed, alpha));
  }
}

// ---------------------------------------------------------------- tail_risks

namespace {

// tail_risks must equal tail_risk on a copy, bit for bit, for every confidence.
void expect_tail_risks_match(const std::vector<double>& pnl, std::span<const double> conf,
                             mcr::ThreadPool* pool) {
  const auto before = pnl;
  const auto got = mcr::tail_risks(pnl, conf, pool);
  ASSERT_EQ(got.size(), conf.size());
  for (std::size_t i = 0; i < conf.size(); ++i) {
    auto copy = pnl;
    expect_same_tail(got[i], mcr::tail_risk(copy, conf[i]));
  }
  EXPECT_EQ(pnl, before);  // input untouched
}

}  // namespace

TEST(TailRisks, MatchTailRiskOnSmallAndLargeSamples) {
  const double conf[] = {0.5, 0.9, 0.95, 0.99, 0.999, 0.9999};
  mcr::ThreadPool pool(4);
  // Below the filtering threshold (copy path) and above it (filtered path).
  for (std::uint64_t n : {std::uint64_t{1}, std::uint64_t{1000}, 4 * mcr::kPathsPerChunk - 1,
                          std::uint64_t{1'000'003}}) {
    const auto pnl = one_asset_pnl({100.0, 0.05, 0.3}, 50.0, 10.0 / 252.0, n, 12);
    const double* first = conf;
    std::span<const double> cs(first, std::size(conf));
    if (n == 1) cs = cs.subspan(0, 1);
    expect_tail_risks_match(pnl, cs, nullptr);
    expect_tail_risks_match(pnl, cs, &pool);
  }
}

TEST(TailRisks, ExactWithHeavyTies) {
  // Only 7 distinct values, so the pivot and the VaR sit on long runs of ties.
  std::vector<double> pnl(500'000);
  for (std::size_t i = 0; i < pnl.size(); ++i) pnl[i] = static_cast<double>((i * 7919) % 7) - 3.0;
  const double conf[] = {0.9, 0.99, 0.999};
  mcr::ThreadPool pool(3);
  expect_tail_risks_match(pnl, conf, nullptr);
  expect_tail_risks_match(pnl, conf, &pool);
}

TEST(TailRisks, FallsBackWhenThePivotIsTooLow) {
  // The sampled positions (every 15th value here) hold the smallest values, so
  // the pivot lands among them and leaves ~8k candidates for a 100k tail. The
  // result must still be exact.
  constexpr std::uint64_t kN = 1'000'000;
  const std::uint64_t stride = kN / (1 << 16);
  std::vector<double> pnl(kN);
  for (std::uint64_t i = 0; i < kN; ++i)
    pnl[i] = i % stride == 0 ? -1e6 - static_cast<double>(i) : static_cast<double>(i % 1000);
  const double conf[] = {0.9, 0.99};
  mcr::ThreadPool pool(4);
  expect_tail_risks_match(pnl, conf, nullptr);
  expect_tail_risks_match(pnl, conf, &pool);
}

TEST(TailRisks, NoConfidencesAndInvalidInput) {
  const std::vector<double> pnl(10, 1.0);
  EXPECT_TRUE(mcr::tail_risks(pnl, {}).empty());
  const double bad[] = {1.0};
  EXPECT_THROW((void)mcr::tail_risks(pnl, bad), std::invalid_argument);
  const double ok[] = {0.9};
  EXPECT_THROW((void)mcr::tail_risks(std::span<const double>{}, ok), std::invalid_argument);
}

TEST(SimulateRisk, MomentsAreChunkedInPathOrderAndConfidenceOrderDoesNotMatter) {
  const mcr::CorrelatedGbm model({{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}},
                                 mcr::Matrix::identity(2), 5.0 / 252.0);
  const mcr::Portfolio pf{{10.0, -15.0}};
  constexpr std::uint64_t kPaths = 100'000;
  const double up[] = {0.95, 0.99}, down[] = {0.99, 0.95};
  const auto a = mcr::simulate_risk(model, pf, kPaths, 4, up);
  const auto b = mcr::simulate_risk(model, pf, kPaths, 4, down);
  expect_same_tail(a.tails[0], b.tails[1]);
  expect_same_tail(a.tails[1], b.tails[0]);

  // Reference: LaneMoments over each chunk in path order, chunks merged in order.
  std::vector<double> pnl(kPaths);
  mcr::simulate_pnl(model, pf, 4, 0, kPaths, pnl);
  mcr::Moments path_order;
  for (std::uint64_t c = 0; c < mcr::chunk_count(kPaths); ++c) {
    const auto r = mcr::chunk_range(c, kPaths);
    mcr::LaneMoments part;
    part.add(pnl.data() + r.first, static_cast<std::size_t>(r.last - r.first));
    path_order.merge(part.total());
  }
  for (const auto* r : {&a, &b}) {
    EXPECT_EQ(r->pnl.count(), kPaths);
    EXPECT_TRUE(same_bits(r->pnl.mean(), path_order.mean()));
    EXPECT_TRUE(same_bits(r->pnl.variance(), path_order.variance()));
  }
}

// ---------------------------------------------------------------- norm_inv

TEST(NormInv, KnownQuantiles) {
  EXPECT_EQ(mcr::analytic::norm_inv(0.5), 0.0);
  EXPECT_NEAR(mcr::analytic::norm_inv(0.975), 1.959963984540054, 1e-15);
  EXPECT_NEAR(mcr::analytic::norm_inv(0.99), 2.3263478740408408, 1e-15);
  EXPECT_NEAR(mcr::analytic::norm_inv(0.025), -1.959963984540054, 1e-15);
  EXPECT_EQ(mcr::analytic::norm_inv(0.0), -std::numeric_limits<double>::infinity());
  EXPECT_EQ(mcr::analytic::norm_inv(1.0), std::numeric_limits<double>::infinity());
  EXPECT_TRUE(std::isnan(mcr::analytic::norm_inv(-0.1)));
  EXPECT_TRUE(std::isnan(mcr::analytic::norm_inv(1.1)));
  EXPECT_TRUE(std::isnan(mcr::analytic::norm_inv(std::nan(""))));
}

TEST(NormInv, RoundTripsThroughNormCdfToTwelveDigits) {
  // Compare tail masses relative to the smaller tail, which is where the
  // information is: for p > 0.5 compare 1 - p (exact in double) with Phi(-x).
  std::vector<double> ps{1e-300, 1e-100, 1e-20, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 0.01,
                         0.025,  0.05,   0.0749, 0.075, 0.0751, 0.1, 0.25, 0.4, 0.4999, 0.5};
  for (std::size_t i = 0, n = ps.size(); i < n; ++i) ps.push_back(1.0 - ps[i]);
  for (int i = 1; i < 20'000; ++i) ps.push_back(i / 20'000.0);

  for (double p : ps) {
    const double x = mcr::analytic::norm_inv(p);
    if (p < 0.5) {
      EXPECT_LE(std::abs(mcr::bs::norm_cdf(x) - p), 1e-12 * p) << "p=" << p;
    } else {
      const double tail = 1.0 - p;
      EXPECT_LE(std::abs(mcr::bs::norm_cdf(-x) - tail), 1e-12 * tail) << "p=" << p;
    }
  }
}

TEST(NormInv, Antisymmetric) {
  // Dyadic p so that 1 - p is exact; for p like 1e-10 the double 1 - p is a
  // different probability and the two quantiles legitimately differ.
  for (double p : {0x1p-40, 0x1p-20, 0x1p-7, 0.125, 0.3125, 0.375})
    EXPECT_EQ(mcr::analytic::norm_inv(p), -mcr::analytic::norm_inv(1.0 - p)) << p;
}

// ---------------------------------------------------------------- vs closed form

namespace {

struct Case {
  mcr::Asset asset;
  double quantity;
  double horizon;
  double confidence;
};

// MC VaR and CVaR within 4 standard errors of the exact lognormal values.
//   SE(VaR)  = sqrt(alpha (1 - alpha) / n) / f_L(VaR), f_L the loss density
//   SE(CVaR) = sqrt((Var[L | tail] + alpha (CVaR - VaR)^2) / (n (1 - alpha)))
void check_against_closed_form(const Case& c, std::uint64_t n, std::uint64_t seed) {
  const auto exact =
      mcr::analytic::single_asset_tail_risk(c.asset, c.quantity, c.horizon, c.confidence);
  auto pnl = one_asset_pnl(c.asset, c.quantity, c.horizon, n, seed);
  const auto mc = mcr::tail_risk(pnl, c.confidence);

  const double m = mcr::gbm_drift_term(c.asset.drift, c.asset.vol, c.horizon);
  const double s = mcr::gbm_vol_term(c.asset.vol, c.horizon);
  const double z = c.quantity > 0 ? mcr::analytic::norm_inv(1.0 - c.confidence)
                                  : mcr::analytic::norm_inv(c.confidence);
  // L = -q S0 (e^{m + s Z} - 1) is monotone in Z, so f_L = phi(z) / |dL/dZ|.
  const double dl_dz = std::abs(c.quantity) * c.asset.spot * s * std::exp(m + s * z);
  const double density = mcr::analytic::norm_pdf(z) / dl_dz;
  const double nd = static_cast<double>(n);
  const double alpha = c.confidence;
  const double var_se = std::sqrt(alpha * (1.0 - alpha) / nd) / density;

  double tail_mean = 0.0, tail_m2 = 0.0;
  for (std::uint64_t i = 0; i < mc.tail_size; ++i) {
    const double loss = -pnl[i];
    const double d = loss - tail_mean;
    tail_mean += d / static_cast<double>(i + 1);
    tail_m2 += d * (loss - tail_mean);
  }
  const double tail_var = tail_m2 / static_cast<double>(mc.tail_size - 1);
  const double cvar_se = std::sqrt((tail_var + alpha * (mc.cvar - mc.var) * (mc.cvar - mc.var)) /
                                   (nd * (1.0 - alpha)));

  EXPECT_NEAR(mc.var, exact.var, 4.0 * var_se) << "q=" << c.quantity << " alpha=" << alpha;
  EXPECT_NEAR(mc.cvar, exact.cvar, 4.0 * cvar_se) << "q=" << c.quantity << " alpha=" << alpha;
  EXPECT_GT(exact.cvar, exact.var);
}

}  // namespace

TEST(VarCvar, OneAssetLongMatchesClosedForm) {
  for (double alpha : {0.95, 0.99, 0.999})
    check_against_closed_form({{100.0, 0.08, 0.30}, 100.0, 10.0 / 252.0, alpha}, 2'000'000, 21);
}

TEST(VarCvar, OneAssetShortMatchesClosedForm) {
  for (double alpha : {0.95, 0.99, 0.999})
    check_against_closed_form({{100.0, 0.08, 0.30}, -100.0, 10.0 / 252.0, alpha}, 2'000'000, 22);
}

TEST(VarCvar, LongHorizonWhereTheNormalApproximationFails) {
  // One year at 60% vol: the P&L is visibly lognormal. Check the closed form
  // still holds, and that the delta-normal answer is far outside the MC error,
  // so the test above could tell the two apart.
  const Case c{{100.0, 0.05, 0.60}, -10.0, 1.0, 0.99};
  check_against_closed_form(c, 2'000'000, 23);

  const auto exact = mcr::analytic::single_asset_tail_risk(c.asset, c.quantity, c.horizon,
                                                           c.confidence);
  const double sd = std::abs(c.quantity) * c.asset.spot * c.asset.vol * std::sqrt(c.horizon);
  const double normal_var = sd * mcr::analytic::norm_inv(c.confidence);
  EXPECT_GT(std::abs(exact.var - normal_var) / exact.var, 0.25);
}

TEST(VarCvar, ZeroPositionHasNoRisk) {
  const auto r = mcr::analytic::single_asset_tail_risk({100.0, 0.05, 0.2}, 0.0, 1.0, 0.99);
  EXPECT_EQ(r.var, 0.0);
  EXPECT_EQ(r.cvar, 0.0);
}
