// Antithetic sampling and the terminal-spot control variate in price_gbm.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"

namespace {

const mcr::McOptions kMethods[] = {
    {false, false}, {true, false}, {false, true}, {true, true}};

const char* name(const mcr::McOptions& o) {
  if (o.antithetic && o.control_variate) return "antithetic + control variate";
  if (o.antithetic) return "antithetic";
  if (o.control_variate) return "control variate";
  return "plain";
}

struct Forward {  // payoff = terminal spot
  double operator()(double s) const noexcept { return s; }
};

}  // namespace

TEST(VarianceReduction, EveryMethodAgreesWithBlackScholes) {
  const mcr::bs::Params atm{100.0, 100.0, 0.05, 0.2, 1.0};
  const mcr::bs::Params otm{100.0, 130.0, 0.03, 0.25, 0.5};
  const mcr::bs::Params itm_put{100.0, 115.0, 0.02, 0.3, 2.0};
  for (const auto& o : kMethods) {
    const auto a = mcr::price_gbm(atm, mcr::CallPayoff{atm.strike}, 1'000'000, 1, nullptr, o);
    EXPECT_NEAR(a.price, mcr::bs::call(atm), 4.0 * a.std_error) << name(o);
    const auto b = mcr::price_gbm(otm, mcr::CallPayoff{otm.strike}, 1'000'000, 2, nullptr, o);
    EXPECT_NEAR(b.price, mcr::bs::call(otm), 4.0 * b.std_error) << name(o);
    const auto c = mcr::price_gbm(itm_put, mcr::PutPayoff{itm_put.strike}, 1'000'000, 3, nullptr, o);
    EXPECT_NEAR(c.price, mcr::bs::put(itm_put), 4.0 * c.std_error) << name(o);
    EXPECT_EQ(a.paths, 1'000'000u);
    EXPECT_EQ(a.samples, o.antithetic ? 500'000u : 1'000'000u);
  }
}

TEST(VarianceReduction, ReportedStandardErrorMatchesTheSpreadOfPrices) {
  // 400 independent runs of 4096 paths: the standard deviation of the prices
  // must match the standard error each run reports (to within ~15%, three to
  // four standard errors of the spread itself), and the runs must average to
  // Black-Scholes.
  const mcr::bs::Params p{100.0, 105.0, 0.04, 0.25, 1.0};
  const double exact = mcr::bs::call(p);
  constexpr int kRuns = 400;
  for (const auto& o : kMethods) {
    double sum = 0.0, sum_sq = 0.0, se_sum = 0.0;
    for (int k = 0; k < kRuns; ++k) {
      const auto r = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, 4096,
                                    1000 + static_cast<std::uint64_t>(k), nullptr, o);
      sum += r.price;
      sum_sq += r.price * r.price;
      se_sum += r.std_error;
    }
    const double mean = sum / kRuns;
    const double sd = std::sqrt((sum_sq - kRuns * mean * mean) / (kRuns - 1));
    const double reported = se_sum / kRuns;
    EXPECT_GT(sd / reported, 0.85) << name(o);
    EXPECT_LT(sd / reported, 1.15) << name(o);
    EXPECT_NEAR(mean, exact, 4.0 * sd / std::sqrt(double{kRuns})) << name(o);
  }
}

TEST(VarianceReduction, EachMethodReducesTheErrorAtTheMoney) {
  // Conservative bounds; the benchmarks measure the actual factors.
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.2, 1.0};
  const mcr::CallPayoff call{p.strike};
  constexpr std::uint64_t kN = 400'000;
  const double plain = mcr::price_gbm(p, call, kN, 5).std_error;
  const double anti = mcr::price_gbm(p, call, kN, 5, nullptr, {true, false}).std_error;
  const double cv = mcr::price_gbm(p, call, kN, 5, nullptr, {false, true}).std_error;
  const double both = mcr::price_gbm(p, call, kN, 5, nullptr, {true, true}).std_error;
  EXPECT_LT(anti, 0.85 * plain);
  EXPECT_LT(cv, 0.6 * plain);
  EXPECT_LT(both, 0.6 * plain);
}

TEST(VarianceReduction, ControlVariateIsExactWhenThePayoffIsTheControl) {
  // Y = X: b = 1 and the residual is zero, so the price is S0 up to rounding.
  const mcr::bs::Params p{80.0, 0.0, 0.03, 0.4, 2.0};
  for (bool anti : {false, true}) {
    const auto r = mcr::price_gbm(p, Forward{}, 100'000, 9, nullptr, {anti, true});
    EXPECT_NEAR(r.price, p.spot, 1e-12 * p.spot) << anti;
    EXPECT_NEAR(r.cv_beta, 1.0, 1e-12) << anti;
    EXPECT_LT(r.std_error, 1e-12 * p.spot) << anti;
  }
}

TEST(VarianceReduction, AntitheticPairsCancelOddPayoffs) {
  // A payoff linear in z is cancelled exactly by its antithetic partner. The
  // forward S_T = S0 exp(-vol^2/2 + vol z) is nearly linear at tiny vol: the
  // pair leaves only the quadratic term S0 vol^2 z^2 / 2, so the standard error
  // drops by a factor of about vol (1e-3 here) against plain sampling.
  const mcr::bs::Params p{100.0, 0.0, 0.0, 0.001, 1.0};
  const auto plain = mcr::price_gbm(p, Forward{}, 200'000, 4);
  const auto anti = mcr::price_gbm(p, Forward{}, 200'000, 4, nullptr, {true, false});
  EXPECT_LT(anti.std_error, 5e-3 * plain.std_error);
  EXPECT_GT(anti.std_error, 2e-4 * plain.std_error);  // and not more: it is not exact
}

TEST(VarianceReduction, AntitheticNeedsAnEvenPathCount) {
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.2, 1.0};
  EXPECT_THROW((void)mcr::price_gbm(p, mcr::CallPayoff{100.0}, 1001, 1, nullptr, {true, false}),
               std::invalid_argument);
  EXPECT_NO_THROW((void)mcr::price_gbm(p, mcr::CallPayoff{100.0}, 1001, 1, nullptr, {false, true}));
  EXPECT_EQ(mcr::price_gbm(p, mcr::CallPayoff{100.0}, 0, 1, nullptr, {true, true}).samples, 0u);
}

TEST(VarianceReduction, PlainOptionsGiveThePlainEstimator) {
  // McOptions{} must not change a bit of the plain estimator (also pinned by
  // the golden test).
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.2, 1.0};
  const auto a = mcr::price_gbm(p, mcr::CallPayoff{100.0}, 50'001, 8);
  mcr::Moments seq;
  for (std::uint64_t c = 0; c < mcr::chunk_count(50'001); ++c) {
    const auto r = mcr::chunk_range(c, 50'001);
    seq.merge(mcr::gbm_moments(p, mcr::CallPayoff{100.0}, 8, r.first, r.last));
  }
  EXPECT_EQ(a.price, seq.mean());
  EXPECT_EQ(a.std_error, seq.std_error());
  EXPECT_EQ(a.cv_beta, 0.0);
}
