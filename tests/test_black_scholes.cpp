#include <gtest/gtest.h>

#include <cmath>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"

namespace {
const mcr::bs::Params kAtm{100.0, 100.0, 0.05, 0.20, 1.0};
}

TEST(BlackScholes, TextbookValue) {
  // S=K=100, r=5%, sigma=20%, T=1  ->  C = 10.4506, P = 5.5735
  EXPECT_NEAR(mcr::bs::call(kAtm), 10.4506, 1e-4);
  EXPECT_NEAR(mcr::bs::put(kAtm), 5.5735, 1e-4);
}

TEST(BlackScholes, PutCallParity) {
  const double lhs = mcr::bs::call(kAtm) - mcr::bs::put(kAtm);
  const double rhs = kAtm.spot - kAtm.strike * std::exp(-kAtm.rate * kAtm.expiry);
  EXPECT_NEAR(lhs, rhs, 1e-12);
}

TEST(MonteCarlo, CallConvergesToBlackScholes) {
  const auto r = mcr::price_gbm(kAtm, mcr::CallPayoff{kAtm.strike}, 2'000'000, 42);
  EXPECT_NEAR(r.price, mcr::bs::call(kAtm), 4.0 * r.std_error);
  EXPECT_LT(r.std_error, 0.02);
}

TEST(MonteCarlo, PutConvergesToBlackScholes) {
  const auto r = mcr::price_gbm(kAtm, mcr::PutPayoff{kAtm.strike}, 2'000'000, 42);
  EXPECT_NEAR(r.price, mcr::bs::put(kAtm), 4.0 * r.std_error);
}

TEST(MonteCarlo, OutOfTheMoneyCall) {
  const mcr::bs::Params p{100.0, 130.0, 0.03, 0.25, 0.5};
  const auto r = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, 4'000'000, 7);
  EXPECT_NEAR(r.price, mcr::bs::call(p), 4.0 * r.std_error);
}

TEST(MonteCarlo, ErrorShrinksLikeInverseRootN) {
  const auto small = mcr::price_gbm(kAtm, mcr::CallPayoff{kAtm.strike}, 100'000, 1);
  const auto big = mcr::price_gbm(kAtm, mcr::CallPayoff{kAtm.strike}, 1'600'000, 1);
  // 16x paths -> ~4x smaller standard error.
  EXPECT_NEAR(small.std_error / big.std_error, 4.0, 0.2);
}

TEST(MonteCarlo, ReproducibleForSameSeed) {
  const auto a = mcr::price_gbm(kAtm, mcr::CallPayoff{kAtm.strike}, 50'000, 5);
  const auto b = mcr::price_gbm(kAtm, mcr::CallPayoff{kAtm.strike}, 50'000, 5);
  EXPECT_EQ(a.price, b.price);
  EXPECT_EQ(a.std_error, b.std_error);
}
