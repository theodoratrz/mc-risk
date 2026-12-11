#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/moments.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk_analytic.hpp"

namespace {

mcr::Matrix from_rows(std::size_t n, std::initializer_list<double> v) {
  mcr::Matrix m(n, n);
  std::size_t k = 0;
  for (double x : v) {
    m(k / n, k % n) = x;
    ++k;
  }
  return m;
}

// Four assets with mixed-sign correlations and a ten-day horizon.
const std::vector<mcr::Asset> kAssets{
    {100.0, 0.08, 0.20}, {50.0, 0.05, 0.35}, {200.0, 0.03, 0.15}, {20.0, 0.10, 0.50}};
const mcr::Matrix kRho = from_rows(4, {
                                          1.00, 0.50, 0.20, -0.30,  //
                                          0.50, 1.00, 0.40, 0.10,   //
                                          0.20, 0.40, 1.00, -0.20,  //
                                          -0.30, 0.10, -0.20, 1.00,
                                      });
constexpr double kHorizon = 10.0 / 252.0;

// Records every terminal spot accumulate_gbm produces, in path order.
struct CaptureSpot {
  std::vector<double>* out;
  double operator()(double s) const {
    out->push_back(s);
    return 0.0;
  }
};

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

}  // namespace

TEST(CorrelatedGbm, OneAssetPathMatchesSingleAssetPricerBitForBit) {
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.20, 1.0};
  constexpr std::uint64_t kSeed = 42, kPaths = 20'000;
  std::vector<double> reference;
  reference.reserve(kPaths);
  mcr::Moments unused;
  mcr::accumulate_gbm(p, CaptureSpot{&reference}, kSeed, 0, kPaths, unused);

  const mcr::CorrelatedGbm model({{p.spot, p.rate, p.vol}}, mcr::Matrix::identity(1), p.expiry);
  double s = 0.0;
  for (std::uint64_t i = 0; i < kPaths; ++i) {
    model.terminal_prices(kSeed, i, std::span<double>(&s, 1));
    ASSERT_TRUE(same_bits(s, reference[i])) << "path " << i << ": " << s << " vs " << reference[i];
  }
}

TEST(CorrelatedGbm, FirstAssetIsUnaffectedByTheOthers) {
  // Row 0 of L is (1, 0, ...), so asset 0 sees exactly z_0.
  const mcr::CorrelatedGbm multi(kAssets, kRho, kHorizon);
  const mcr::CorrelatedGbm single({kAssets[0]}, mcr::Matrix::identity(1), kHorizon);
  std::vector<double> prices(kAssets.size());
  double s = 0.0;
  for (std::uint64_t i = 0; i < 1000; ++i) {
    multi.terminal_prices(7, i, prices);
    single.terminal_prices(7, i, std::span<double>(&s, 1));
    ASSERT_TRUE(same_bits(prices[0], s)) << "path " << i;
  }
}

TEST(CorrelatedGbm, LogReturnsHaveTheTargetCorrelation) {
  const mcr::CorrelatedGbm model(kAssets, kRho, kHorizon);
  const std::size_t n = kAssets.size();
  constexpr std::uint64_t kPaths = 400'000;

  // Standardised log-returns are exactly (L z)_k up to rounding.
  std::vector<double> sum(n, 0.0), cross(n * n, 0.0);
  std::vector<double> prices(n), x(n);
  for (std::uint64_t i = 0; i < kPaths; ++i) {
    model.terminal_prices(3, i, prices);
    for (std::size_t k = 0; k < n; ++k) {
      const auto& a = kAssets[k];
      x[k] = (std::log(prices[k] / a.spot) - mcr::gbm_drift_term(a.drift, a.vol, kHorizon)) /
             mcr::gbm_vol_term(a.vol, kHorizon);
      sum[k] += x[k];
    }
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t c = 0; c < n; ++c) cross[r * n + c] += x[r] * x[c];
  }
  const double np = static_cast<double>(kPaths);
  auto cov = [&](std::size_t r, std::size_t c) {
    return cross[r * n + c] / np - (sum[r] / np) * (sum[c] / np);
  };
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t c = r + 1; c < n; ++c) {
      const double sample = cov(r, c) / std::sqrt(cov(r, r) * cov(c, c));
      const double rho = kRho(r, c);
      const double se = (1.0 - rho * rho) / std::sqrt(np);
      EXPECT_NEAR(sample, rho, 4.0 * se) << r << "," << c;
    }
}

TEST(SimulatePnl, MeanAndVarianceMatchExactLognormalMoments) {
  const mcr::CorrelatedGbm model(kAssets, kRho, kHorizon);
  const mcr::Portfolio pf{{10.0, -20.0, 5.0, 40.0}};  // one short leg
  constexpr std::uint64_t kPaths = 1'000'000;
  std::vector<double> pnl(kPaths);
  mcr::simulate_pnl(model, pf, 11, 0, kPaths, pnl);

  mcr::Moments m;
  for (double v : pnl) m.add(v);
  const double exact_mean = mcr::analytic::pnl_mean(kAssets, pf, kHorizon);
  const double exact_var = mcr::analytic::pnl_variance(kAssets, kRho, pf, kHorizon);
  EXPECT_NEAR(m.mean(), exact_mean, 4.0 * m.std_error());

  // SE of the sample variance: sqrt((mu4 - sigma^4) / n), with mu4 the sample
  // fourth central moment.
  double mu4 = 0.0;
  for (double v : pnl) {
    const double d = v - m.mean();
    mu4 += d * d * d * d;
  }
  mu4 /= static_cast<double>(kPaths);
  const double var_se =
      std::sqrt((mu4 - m.variance() * m.variance()) / static_cast<double>(kPaths));
  EXPECT_NEAR(m.variance(), exact_var, 4.0 * var_se);
}

TEST(SimulatePnl, ExactVarianceConvergesToDeltaNormalAsHorizonShrinks) {
  const mcr::Portfolio pf{{10.0, -20.0, 5.0, 40.0}};
  double prev_err = 0.0;
  for (double h : {1e-1, 1e-2, 1e-3, 1e-4}) {
    const double exact = mcr::analytic::pnl_variance(kAssets, kRho, pf, h);
    const double dn = mcr::analytic::delta_normal_variance(kAssets, kRho, pf, h);
    const double err = std::abs(exact / dn - 1.0);
    if (prev_err > 0.0) {
      // Relative gap is O(h): shrinking h tenfold shrinks it about tenfold.
      EXPECT_GT(prev_err / err, 8.0) << "h=" << h;
      EXPECT_LT(prev_err / err, 12.0) << "h=" << h;
    }
    prev_err = err;
  }
  EXPECT_LT(prev_err, 1e-3);
}

TEST(CorrelatedGbm, BatchKernelMatchesOnePathAtATime) {
  // Odd and even asset counts (odd ones discard a sine).
  for (std::size_t n_assets : {1u, 2u, 3u, 4u, 5u, 8u, 9u, 13u}) {
    std::vector<mcr::Asset> assets;
    mcr::Matrix rho(n_assets, n_assets);
    for (std::size_t i = 0; i < n_assets; ++i) {
      assets.push_back({50.0 + 10.0 * static_cast<double>(i), 0.03, 0.15 + 0.05 * static_cast<double>(i)});
      for (std::size_t j = 0; j < n_assets; ++j) rho(i, j) = i == j ? 1.0 : 0.4;
    }
    const mcr::CorrelatedGbm model(assets, rho, 0.25);
    std::vector<double> batch(n_assets * mcr::kBatch), one(n_assets);
    for (std::uint64_t first : {std::uint64_t{0}, std::uint64_t{5}, std::uint64_t{1} << 40}) {
      model.terminal_prices_batch(3, first, batch);
      for (std::size_t j = 0; j < mcr::kBatch; ++j) {
        model.terminal_prices(3, first + j, one);
        for (std::size_t k = 0; k < n_assets; ++k)
          ASSERT_TRUE(same_bits(batch[k * mcr::kBatch + j], one[k]))
              << n_assets << " assets, path " << first + j << ", asset " << k;
      }
    }
  }
}

TEST(SimulatePnl, ChunkedRunsAreBitIdenticalToOneRun) {
  const mcr::CorrelatedGbm model(kAssets, kRho, kHorizon);
  const mcr::Portfolio pf{{1.0, 2.0, -3.0, 4.0}};
  constexpr std::uint64_t kPaths = 10'007;
  std::vector<double> whole(kPaths), parts(kPaths);
  mcr::simulate_pnl(model, pf, 5, 0, kPaths, whole);
  const std::uint64_t cuts[] = {0, 1, 1000, 1001, 7777, kPaths};
  for (std::size_t c = 0; c + 1 < std::size(cuts); ++c)
    mcr::simulate_pnl(model, pf, 5, cuts[c], cuts[c + 1],
                      std::span<double>(parts).subspan(cuts[c], cuts[c + 1] - cuts[c]));
  EXPECT_EQ(std::memcmp(whole.data(), parts.data(), kPaths * sizeof(double)), 0);
}

TEST(SimulatePnl, DifferentSeedsGiveDifferentPaths) {
  const mcr::CorrelatedGbm model(kAssets, kRho, kHorizon);
  const mcr::Portfolio pf{{1.0, 1.0, 1.0, 1.0}};
  std::vector<double> a(100), b(100);
  mcr::simulate_pnl(model, pf, 1, 0, 100, a);
  mcr::simulate_pnl(model, pf, 2, 0, 100, b);
  EXPECT_NE(a, b);
}

TEST(SimulatePnl, RejectsMismatchedSizes) {
  const mcr::CorrelatedGbm model(kAssets, kRho, kHorizon);
  std::vector<double> out(10);
  EXPECT_THROW(mcr::simulate_pnl(model, mcr::Portfolio{{1.0}}, 1, 0, 10, out),
               std::invalid_argument);
  EXPECT_THROW(mcr::simulate_pnl(model, mcr::Portfolio{{1, 1, 1, 1}}, 1, 0, 11, out),
               std::invalid_argument);
}

TEST(CorrelatedGbm, RejectsInvalidInputs) {
  const auto bad = [](std::vector<mcr::Asset> a, const mcr::Matrix& rho, double h) {
    EXPECT_THROW(mcr::CorrelatedGbm(std::move(a), rho, h), std::invalid_argument);
  };
  const mcr::Asset ok{100.0, 0.05, 0.2};
  bad({}, mcr::Matrix(0, 0), 1.0);                                     // no assets
  bad({ok, ok}, mcr::Matrix::identity(3), 1.0);                        // size mismatch
  bad({ok, ok}, from_rows(2, {1.0, 0.5, 0.5, 0.9}), 1.0);              // diagonal != 1
  bad({ok, ok}, from_rows(2, {1.0, 1.5, 1.5, 1.0}), 1.0);              // |rho| > 1
  bad({ok, ok}, from_rows(2, {1.0, 0.5, 0.4, 1.0}), 1.0);              // asymmetric
  bad({ok, ok}, from_rows(2, {1.0, 1.0, 1.0, 1.0}), 1.0);              // singular
  bad({{0.0, 0.05, 0.2}}, mcr::Matrix::identity(1), 1.0);              // spot <= 0
  bad({{100.0, 0.05, -0.2}}, mcr::Matrix::identity(1), 1.0);           // vol < 0
  bad({{100.0, std::nan(""), 0.2}}, mcr::Matrix::identity(1), 1.0);    // drift NaN
  bad({ok}, mcr::Matrix::identity(1), 0.0);                            // horizon <= 0
  bad({ok}, mcr::Matrix::identity(1), std::numeric_limits<double>::infinity());
}
