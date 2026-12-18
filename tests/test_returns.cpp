// Synthetic returns with a known covariance, the covariance estimator, and GBM
// calibration from prices.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "mcr/returns.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_bits(const mcr::Matrix& a, const mcr::Matrix& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
  for (std::size_t i = 0; i < a.rows(); ++i)
    for (std::size_t j = 0; j < a.cols(); ++j) {
      const double x = a(i, j), y = b(i, j);
      if (std::memcmp(&x, &y, sizeof x) != 0) return false;
    }
  return true;
}

// Five assets, daily scale: vols 1% to 3%, correlations from -0.2 to 0.7.
struct Truth {
  std::vector<double> mean{0.0004, -0.0002, 0.0, 0.0003, 0.0001};
  std::vector<double> vols{0.01, 0.015, 0.02, 0.025, 0.03};
  mcr::Matrix corr{5, 5};
  mcr::Matrix cov{5, 5};
  Truth() {
    const double r[5][5] = {{1.0, 0.7, 0.3, -0.2, 0.1},
                            {0.7, 1.0, 0.4, -0.1, 0.2},
                            {0.3, 0.4, 1.0, 0.0, 0.5},
                            {-0.2, -0.1, 0.0, 1.0, 0.3},
                            {0.1, 0.2, 0.5, 0.3, 1.0}};
    for (std::size_t i = 0; i < 5; ++i)
      for (std::size_t j = 0; j < 5; ++j) corr(i, j) = r[i][j];
    cov = mcr::covariance_from(vols, corr);
  }
};

double frobenius(const mcr::Matrix& a) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.rows(); ++i)
    for (std::size_t j = 0; j < a.cols(); ++j) s += a(i, j) * a(i, j);
  return std::sqrt(s);
}

double frobenius_diff(const mcr::Matrix& a, const mcr::Matrix& b) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.rows(); ++i)
    for (std::size_t j = 0; j < a.cols(); ++j) s += (a(i, j) - b(i, j)) * (a(i, j) - b(i, j));
  return std::sqrt(s);
}

}  // namespace

TEST(CovarianceAccumulator, MatchesTwoPassAndIsExactlySymmetric) {
  const std::vector<std::vector<double>> xs = {
      {1.0, 2.0, -1.0}, {0.5, 2.5, 0.0}, {3.0, -1.0, 2.0}, {2.0, 0.0, 1.0}, {-1.0, 1.0, 0.5}};
  mcr::CovarianceAccumulator acc;
  for (const auto& x : xs) acc.add(x);
  ASSERT_EQ(acc.count(), 5u);
  double mean[3] = {};
  for (const auto& x : xs)
    for (std::size_t i = 0; i < 3; ++i) mean[i] += x[i] / 5.0;
  const auto s = acc.covariance();
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(acc.mean()[i], mean[i], 1e-15);
    for (std::size_t j = 0; j < 3; ++j) {
      double c = 0.0;
      for (const auto& x : xs) c += (x[i] - mean[i]) * (x[j] - mean[j]);
      EXPECT_NEAR(s(i, j), c / 4.0, 1e-14) << i << "," << j;
      EXPECT_EQ(s(i, j), s(j, i));
    }
  }
}

TEST(CovarianceAccumulator, MergeMatchesSequentialAccumulation) {
  const Truth tr;
  const auto r = mcr::synthetic_returns(tr.mean, tr.cov, 1000, 3);
  mcr::CovarianceAccumulator all, a, b;
  std::vector<double> row(5);
  for (std::size_t t = 0; t < r.rows(); ++t) {
    for (std::size_t i = 0; i < 5; ++i) row[i] = r(t, i);
    all.add(row);
    (t < 377 ? a : b).add(row);
  }
  a.merge(b);
  EXPECT_EQ(a.count(), all.count());
  const auto sa = a.covariance(), sall = all.covariance();
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_NEAR(a.mean()[i], all.mean()[i], 1e-17);
    for (std::size_t j = 0; j < 5; ++j) EXPECT_NEAR(sa(i, j), sall(i, j), 1e-16);
  }
  mcr::CovarianceAccumulator empty;
  empty.merge(a);
  EXPECT_TRUE(same_bits(empty.covariance(), a.covariance()));
  EXPECT_THROW(a.add(std::vector<double>(3)), std::invalid_argument);
}

TEST(SyntheticReturns, AreBitIdenticalForAnyThreadCountAndPrefix) {
  const Truth tr;
  constexpr std::uint64_t n = 3 * mcr::kPathsPerChunk + 77;
  const auto serial = mcr::synthetic_returns(tr.mean, tr.cov, n, 11);
  for (std::size_t threads : {1u, 2u, 3u, 8u}) {
    mcr::ThreadPool pool(threads);
    EXPECT_TRUE(same_bits(serial, mcr::synthetic_returns(tr.mean, tr.cov, n, 11, &pool)))
        << threads;
    const auto est = mcr::estimate_covariance(serial, &pool);
    EXPECT_TRUE(same_bits(est.covariance(), mcr::estimate_covariance(serial).covariance()))
        << threads;
  }
  // Row t depends on (seed, t) only: a shorter series is a prefix.
  const auto head = mcr::synthetic_returns(tr.mean, tr.cov, 100, 11);
  for (std::size_t t = 0; t < 100; ++t)
    for (std::size_t i = 0; i < 5; ++i) EXPECT_EQ(head(t, i), serial(t, i));
  // Another seed gives other numbers.
  EXPECT_NE(mcr::synthetic_returns(tr.mean, tr.cov, 1, 12)(0, 0), serial(0, 0));
}

TEST(SyntheticReturns, RejectBadCovariance) {
  const std::vector<double> mean{0.0, 0.0};
  mcr::Matrix bad(2, 2);
  bad(0, 0) = bad(1, 1) = 1.0;
  bad(0, 1) = bad(1, 0) = 1.5;  // not positive definite
  EXPECT_THROW((void)mcr::synthetic_returns(mean, bad, 10, 1), std::invalid_argument);
  EXPECT_THROW((void)mcr::synthetic_returns(mean, mcr::Matrix::identity(3), 10, 1),
               std::invalid_argument);
}

TEST(CovarianceEstimator, EveryEntryIsWithinItsSamplingError) {
  // For Gaussian data Var(S_ij) = (Sigma_ij^2 + Sigma_ii Sigma_jj) / (T - 1)
  // and Var(mean_i) = Sigma_ii / T.
  const Truth tr;
  constexpr std::uint64_t T = 200'000;
  mcr::ThreadPool pool(0);
  const auto est = mcr::estimate_covariance(mcr::synthetic_returns(tr.mean, tr.cov, T, 5, &pool),
                                            &pool);
  const auto s = est.covariance();
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_NEAR(est.mean()[i], tr.mean[i], 4.0 * std::sqrt(tr.cov(i, i) / T)) << i;
    for (std::size_t j = 0; j < 5; ++j) {
      const double sd =
          std::sqrt((tr.cov(i, j) * tr.cov(i, j) + tr.cov(i, i) * tr.cov(j, j)) / (T - 1));
      EXPECT_NEAR(s(i, j), tr.cov(i, j), 4.5 * sd) << i << "," << j;
    }
  }
}

TEST(CovarianceEstimator, RecoversTheTrueMatrixAtRateOneOverSqrtT) {
  // E||S - Sigma||_F^2 = sum_ij (Sigma_ij^2 + Sigma_ii Sigma_jj) / (T - 1), so
  // the relative error times sqrt(T) should stay near a constant c, and fall
  // about sqrt(10) for each tenfold T.
  const Truth tr;
  double k = 0.0;
  for (std::size_t i = 0; i < 5; ++i)
    for (std::size_t j = 0; j < 5; ++j)
      k += tr.cov(i, j) * tr.cov(i, j) + tr.cov(i, i) * tr.cov(j, j);
  const double c = std::sqrt(k) / frobenius(tr.cov);
  mcr::ThreadPool pool(0);
  double prev = 0.0;
  for (std::uint64_t T : {1'000ull, 10'000ull, 100'000ull, 1'000'000ull}) {
    const auto r = mcr::synthetic_returns(tr.mean, tr.cov, T, 17, &pool);
    const double err = frobenius_diff(mcr::estimate_covariance(r, &pool).covariance(), tr.cov) /
                       frobenius(tr.cov);
    const double scaled = err * std::sqrt(static_cast<double>(T - 1)) / c;
    EXPECT_GT(scaled, 0.4) << T;
    EXPECT_LT(scaled, 1.8) << T;
    if (prev > 0.0) EXPECT_LT(err, prev) << T;
    prev = err;
  }
}

TEST(SyntheticReturns, PortfolioVarMatchesTheGaussianClosedForm) {
  // A linear book on Gaussian returns has an exactly normal P&L, so its
  // empirical VaR and CVaR must match gaussian_tail_risk within sampling error.
  // Asymptotic standard errors for a normal with sd s, z = Phi^-1(alpha),
  // tail mass p = 1 - alpha, lambda = phi(z) / p:
  //   VaR:  s sqrt(alpha p / n) / phi(z)
  //   CVaR: s sqrt((1 + z lambda - lambda^2 + alpha (lambda - z)^2) / (n p))
  const Truth tr;
  const std::vector<double> w{1e6, -5e5, 2e5, 8e5, -3e5};
  constexpr std::uint64_t n = 2'000'000;
  mcr::ThreadPool pool(0);
  const auto r = mcr::synthetic_returns(tr.mean, tr.cov, n, 23, &pool);
  std::vector<double> pnl(n);
  for (std::size_t t = 0; t < n; ++t) {
    double v = 0.0;
    for (std::size_t i = 0; i < 5; ++i) v += w[i] * r(t, i);
    pnl[t] = v;
  }
  double mean = 0.0, var = 0.0;
  for (std::size_t i = 0; i < 5; ++i) {
    mean += w[i] * tr.mean[i];
    for (std::size_t j = 0; j < 5; ++j) var += w[i] * w[j] * tr.cov(i, j);
  }
  const double sd = std::sqrt(var);
  for (double alpha : {0.95, 0.99, 0.999}) {
    const auto exact = mcr::analytic::gaussian_tail_risk(mean, sd, alpha);
    std::vector<double> copy = pnl;
    const auto got = mcr::tail_risk(copy, alpha);
    const double p = 1.0 - alpha, z = mcr::analytic::norm_inv(alpha);
    const double phi = mcr::analytic::norm_pdf(z), lambda = phi / p;
    const double se_var = sd * std::sqrt(alpha * p / n) / phi;
    const double se_cvar =
        sd * std::sqrt((1.0 + z * lambda - lambda * lambda + alpha * (lambda - z) * (lambda - z)) /
                       (n * p));
    EXPECT_NEAR(got.var, exact.var, 4.0 * se_var) << alpha;
    EXPECT_NEAR(got.cvar, exact.cvar, 4.0 * se_cvar) << alpha;
  }
}

TEST(Correlation, RoundTripsThroughCovariance) {
  const Truth tr;
  const auto c = mcr::correlation_from_covariance(tr.cov);
  const auto v = mcr::volatilities(tr.cov);
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_NEAR(v[i], tr.vols[i], 1e-17);
    EXPECT_EQ(c(i, i), 1.0);
    for (std::size_t j = 0; j < 5; ++j) {
      EXPECT_NEAR(c(i, j), tr.corr(i, j), 1e-15);
      EXPECT_EQ(c(i, j), c(j, i));
    }
  }
  mcr::Matrix zero(2, 2);
  zero(0, 0) = 1.0;
  EXPECT_THROW((void)mcr::correlation_from_covariance(zero), std::invalid_argument);
}

TEST(CalibrateGbm, RecoversTheModelFromSimulatedDailyPrices) {
  // Daily log returns of a GBM: mean (mu - sigma^2/2)/252, covariance Sigma/252.
  const Truth tr;
  const std::vector<double> mu{0.08, 0.02, 0.05, -0.03, 0.1};
  std::vector<double> annual_vol(5), daily_mean(5);
  for (std::size_t i = 0; i < 5; ++i) {
    annual_vol[i] = tr.vols[i] * 10.0;  // 10% to 30%
    daily_mean[i] = (mu[i] - 0.5 * annual_vol[i] * annual_vol[i]) / 252.0;
  }
  mcr::Matrix daily_cov = mcr::covariance_from(annual_vol, tr.corr);
  for (std::size_t i = 0; i < 5; ++i)
    for (std::size_t j = 0; j < 5; ++j) daily_cov(i, j) /= 252.0;
  constexpr std::size_t T = 100'000;  // about 400 years
  const auto r = mcr::synthetic_returns(daily_mean, daily_cov, T, 31);
  mcr::Matrix prices(T + 1, 5);
  for (std::size_t i = 0; i < 5; ++i) {
    prices(0, i) = 50.0 + 10.0 * static_cast<double>(i);
    for (std::size_t t = 0; t < T; ++t) prices(t + 1, i) = prices(t, i) * std::exp(r(t, i));
  }
  const auto cal = mcr::calibrate_gbm(prices, 252.0);
  EXPECT_EQ(cal.observations, T);
  const double years = static_cast<double>(T) / 252.0;
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(cal.assets[i].spot, prices(T, i));
    // sd of the vol estimate is about vol / sqrt(2T)
    EXPECT_NEAR(cal.assets[i].vol, annual_vol[i], 4.0 * annual_vol[i] / std::sqrt(2.0 * T)) << i;
    // sd of the drift estimate is about vol / sqrt(years)
    EXPECT_NEAR(cal.assets[i].drift, mu[i], 4.0 * annual_vol[i] / std::sqrt(years)) << i;
    for (std::size_t j = 0; j < 5; ++j) {
      const double rho = tr.corr(i, j);
      EXPECT_NEAR(cal.correlation(i, j), rho, 4.0 * (1.0 - rho * rho) / std::sqrt(T) + 1e-15);
    }
  }
  // The calibrated model is a valid input to the engine.
  EXPECT_NO_THROW(mcr::CorrelatedGbm(cal.assets, cal.correlation, 10.0 / 252.0));
}

TEST(CalibrateGbm, RejectsBadPrices) {
  mcr::Matrix p(3, 1);
  p(0, 0) = 1.0;
  p(1, 0) = 0.0;
  p(2, 0) = 1.0;
  EXPECT_THROW((void)mcr::log_returns(p), std::invalid_argument);
  p(1, 0) = NAN;
  EXPECT_THROW((void)mcr::log_returns(p), std::invalid_argument);
  EXPECT_THROW((void)mcr::calibrate_gbm(mcr::Matrix(2, 1), 252.0), std::invalid_argument);
  p(1, 0) = 1.1;
  EXPECT_THROW((void)mcr::calibrate_gbm(p, 0.0), std::invalid_argument);
}
