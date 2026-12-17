// Delta-normal (Gaussian) VaR and CVaR, and the engine checked against it.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace {

struct Book {
  std::vector<mcr::Asset> assets;
  mcr::Matrix rho;
  mcr::Portfolio pf;
};

// Ten assets, long 7 and short 3, vols 15% to 42%, correlation 0.3.
Book ten_asset_book() {
  constexpr std::size_t n = 10;
  Book b{{}, mcr::Matrix(n, n), {}};
  for (std::size_t i = 0; i < n; ++i) {
    const auto d = static_cast<double>(i);
    b.assets.push_back({50.0 + 10.0 * d, 0.02 + 0.01 * d, 0.15 + 0.03 * d});
    for (std::size_t j = 0; j < n; ++j) b.rho(i, j) = i == j ? 1.0 : 0.3;
    b.pf.quantity.push_back(i % 3 == 2 ? -80.0 : 100.0);
  }
  return b;
}

}  // namespace

TEST(GaussianTailRisk, MatchesStandardNormalValues) {
  // Phi^-1 and phi(Phi^-1(alpha)) / (1 - alpha) for the standard normal, from
  // high-precision references.
  const auto r95 = mcr::analytic::gaussian_tail_risk(0.0, 1.0, 0.95);
  EXPECT_NEAR(r95.var, 1.6448536269514722, 1e-14);
  EXPECT_NEAR(r95.cvar, 2.0627128075074257, 1e-13);
  const auto r99 = mcr::analytic::gaussian_tail_risk(0.0, 1.0, 0.99);
  EXPECT_NEAR(r99.var, 2.3263478740408408, 1e-14);
  EXPECT_NEAR(r99.cvar, 2.6652142203458076, 1e-13);
}

TEST(GaussianTailRisk, ShiftsWithTheMeanAndScalesWithTheSd) {
  const auto unit = mcr::analytic::gaussian_tail_risk(0.0, 1.0, 0.99);
  const auto r = mcr::analytic::gaussian_tail_risk(5.0, 40.0, 0.99);
  EXPECT_NEAR(r.var, 40.0 * unit.var - 5.0, 1e-12);
  EXPECT_NEAR(r.cvar, 40.0 * unit.cvar - 5.0, 1e-12);
  const auto zero = mcr::analytic::gaussian_tail_risk(3.0, 0.0, 0.99);
  EXPECT_EQ(zero.var, -3.0);
  EXPECT_EQ(zero.cvar, -3.0);
}

TEST(GaussianTailRisk, RejectsBadInputs) {
  using mcr::analytic::gaussian_tail_risk;
  EXPECT_THROW((void)gaussian_tail_risk(0.0, 1.0, 0.0), std::invalid_argument);
  EXPECT_THROW((void)gaussian_tail_risk(0.0, 1.0, 1.0), std::invalid_argument);
  EXPECT_THROW((void)gaussian_tail_risk(0.0, -1.0, 0.99), std::invalid_argument);
  EXPECT_THROW((void)gaussian_tail_risk(0.0, NAN, 0.99), std::invalid_argument);
  EXPECT_THROW((void)gaussian_tail_risk(INFINITY, 1.0, 0.99), std::invalid_argument);
}

TEST(DeltaNormalTailRisk, OneAssetIsTheHandFormula) {
  const mcr::Asset a{80.0, 0.06, 0.25};
  const double h = 10.0 / 252.0, q = -30.0;
  const auto r = mcr::analytic::delta_normal_tail_risk({a}, mcr::Matrix::identity(1),
                                                       mcr::Portfolio{{q}}, h, 0.99);
  const double w = q * a.spot;
  const double mean = w * a.drift * h, sd = std::abs(w) * a.vol * std::sqrt(h);
  EXPECT_NEAR(r.var, sd * 2.3263478740408408 - mean, 1e-10);
  EXPECT_NEAR(r.cvar, sd * 2.6652142203458076 - mean, 1e-10);
}

TEST(DeltaNormalTailRisk, UsesTheCorrelation) {
  // Two equal long positions: variance (1 + rho) times twice one position's.
  const mcr::Asset a{100.0, 0.0, 0.2};
  for (double rho : {-0.5, 0.0, 0.8}) {
    mcr::Matrix c(2, 2);
    c(0, 0) = c(1, 1) = 1.0;
    c(0, 1) = c(1, 0) = rho;
    const auto r = mcr::analytic::delta_normal_tail_risk({a, a}, c, mcr::Portfolio{{1.0, 1.0}},
                                                         1.0, 0.99);
    EXPECT_NEAR(r.var, std::sqrt(2.0 * (1.0 + rho)) * 20.0 * 2.3263478740408408, 1e-10) << rho;
  }
}

TEST(DeltaNormalTailRisk, RefusesOptionsAndSizeMismatches) {
  const mcr::Asset a{100.0, 0.0, 0.2};
  mcr::Portfolio pf{{1.0}};
  pf.options = {{0, mcr::OptionKind::call, 100.0, 0.5, 1.0}};
  EXPECT_THROW((void)mcr::analytic::delta_normal_tail_risk({a}, mcr::Matrix::identity(1), pf,
                                                           0.1, 0.99),
               std::invalid_argument);
  EXPECT_THROW((void)mcr::analytic::delta_normal_tail_risk({a}, mcr::Matrix::identity(1),
                                                           mcr::Portfolio{{1.0, 2.0}}, 0.1, 0.99),
               std::invalid_argument);
}

TEST(DeltaNormalTailRisk, EngineConvergesToItAsTheHorizonShrinks) {
  // The engine's P&L is a sum of lognormals, so its VaR and CVaR differ from
  // the delta-normal ones by a relative O(sigma sqrt(h)). Measured on this
  // book with 4M paths: VaR at 99% off by -3.9% at 10 days, -1.2% at 1 day,
  // -0.2% at 0.1 day, and within Monte Carlo noise (about 0.1%) at 0.01 day.
  const auto b = ten_asset_book();
  mcr::ThreadPool pool(0);
  const double conf[] = {0.99, 0.999};
  double prev[2] = {0.0, 0.0};
  const double days[] = {10.0, 1.0, 0.1, 0.01};
  for (std::size_t s = 0; s < 4; ++s) {
    const double h = days[s] / 252.0;
    const mcr::CorrelatedGbm model(b.assets, b.rho, h);
    const auto r = mcr::simulate_risk(model, b.pf, 4'000'000, 7, conf, &pool);
    for (std::size_t k = 0; k < 2; ++k) {
      const auto dn = mcr::analytic::delta_normal_tail_risk(b.assets, b.rho, b.pf, h, conf[k]);
      const double err = std::abs(r.tails[k].var / dn.var - 1.0);
      const double cerr = std::abs(r.tails[k].cvar / dn.cvar - 1.0);
      if (s > 0 && s < 3) {  // bias-dominated: each tenfold cut in h cuts the error >2.5x
        EXPECT_LT(err, prev[k] / 2.5) << days[s] << " days, " << conf[k];
      }
      if (s == 3) {  // noise-dominated: within 0.5% (about 4 standard errors at 99.9%)
        EXPECT_LT(err, 5e-3) << conf[k];
        EXPECT_LT(cerr, 5e-3) << conf[k];
      }
      prev[k] = err;
    }
  }
}
