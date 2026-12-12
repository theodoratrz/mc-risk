// European options in the portfolio: revalued at the horizon with Black-Scholes
// in the batch kernel. Checked against black_scholes.hpp, a one-path reference,
// and exact VaR and CVaR of one-asset option books.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mcr/black_scholes.hpp"
#include "mcr/fastmath.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace {

using mcr::EuropeanOption;
using mcr::OptionKind;

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

const mcr::Asset kAsset{100.0, 0.08, 0.30};
constexpr double kHorizon = 10.0 / 252.0;
constexpr double kRate = 0.03;

struct OneAssetBook {
  const char* name;
  mcr::Portfolio pf;
};

// Short 100 calls and 130 puts at the money: at 99.9% the tail splits about
// 46/54 between falls (z < -3.31) and rises (z > 3.27). A 1:1 straddle's tail is
// 99% rises, as the lognormal makes rises larger.
mcr::Portfolio balanced_straddle() {
  return {{0.0},
          {{0, OptionKind::call, 100.0, 0.25, -100.0}, {0, OptionKind::put, 100.0, 0.25, -130.0}},
          kRate};
}

// Three-month options.
std::vector<OneAssetBook> one_asset_books() {
  const auto opt = [](OptionKind k, double strike, double n) {
    return EuropeanOption{0, k, strike, 0.25, n};
  };
  return {
      {"long call", {{0.0}, {opt(OptionKind::call, 100.0, 100.0)}, kRate}},
      {"short put", {{0.0}, {opt(OptionKind::put, 95.0, -100.0)}, kRate}},
      {"short straddle",
       {{0.0}, {opt(OptionKind::call, 100.0, -100.0), opt(OptionKind::put, 100.0, -100.0)}, kRate}},
      {"covered call", {{100.0}, {opt(OptionKind::call, 105.0, -100.0)}, kRate}},
      {"balanced straddle", balanced_straddle()},
  };
}

mcr::CorrelatedGbm one_asset_model() {
  return {{kAsset}, mcr::Matrix::identity(1), kHorizon};
}

// A three-asset book with options on two of the assets, one of them expiring
// at the horizon (intrinsic value), and a plain position on the third.
struct Book {
  mcr::CorrelatedGbm model;
  mcr::Portfolio pf;
};
Book mixed_book() {
  mcr::Matrix rho(3, 3);
  const double r[3][3] = {{1.0, 0.5, -0.2}, {0.5, 1.0, 0.1}, {-0.2, 0.1, 1.0}};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) rho(i, j) = r[i][j];
  const double h = 10.0 / 252.0;
  mcr::CorrelatedGbm model({{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}, {250.0, 0.08, 0.15}}, rho, h);
  mcr::Portfolio pf{{10.0, 0.0, -3.0},
                    {{0, OptionKind::call, 105.0, 0.5, -20.0},
                     {0, OptionKind::put, 90.0, 0.5, 15.0},
                     {1, OptionKind::put, 40.0, h, -50.0},
                     {1, OptionKind::call, 38.0, 1.0, 30.0}},
                    0.04};
  return {std::move(model), std::move(pf)};
}

}  // namespace

// ---------------------------------------------------------------- pricing

TEST(Options, ValueTodayMatchesBlackScholes) {
  for (double strike : {60.0, 90.0, 100.0, 110.0, 160.0})
    for (double expiry : {0.05, 0.5, 3.0})
      for (OptionKind kind : {OptionKind::call, OptionKind::put}) {
        const EuropeanOption o{0, kind, strike, expiry, 1.0};
        const mcr::detail::OptionTerms t(o, kAsset.vol, kRate, expiry);
        const double got = mcr::detail::option_value(t, kAsset.spot);
        const mcr::bs::Params p{kAsset.spot, strike, kRate, kAsset.vol, expiry};
        const double want = kind == OptionKind::call ? mcr::bs::call(p) : mcr::bs::put(p);
        EXPECT_NEAR(got, want, 1e-13 * kAsset.spot) << strike << " " << expiry;
      }
}

TEST(Options, PutCallParityAndDelta) {
  for (double s : {50.0, 95.0, 100.0, 130.0, 400.0}) {
    const EuropeanOption c{0, OptionKind::call, 100.0, 1.0, 1.0};
    const EuropeanOption p{0, OptionKind::put, 100.0, 1.0, 1.0};
    const mcr::detail::OptionTerms tc(c, 0.3, kRate, 0.75), tp(p, 0.3, kRate, 0.75);
    EXPECT_NEAR(mcr::detail::option_value(tc, s) - mcr::detail::option_value(tp, s),
                s - 100.0 * std::exp(-kRate * 0.75), 1e-13 * s);
    // Delta against a central difference; call delta - put delta = 1.
    const double ds = 1e-5 * s;
    const double fd =
        (mcr::detail::option_value(tc, s + ds) - mcr::detail::option_value(tc, s - ds)) / (2.0 * ds);
    EXPECT_NEAR(mcr::detail::option_delta(tc, s), fd, 1e-7) << s;
    EXPECT_NEAR(mcr::detail::option_delta(tc, s) - mcr::detail::option_delta(tp, s), 1.0, 1e-15);
  }
}

TEST(Options, ExpiringAtTheHorizonPaysIntrinsicValue) {
  const EuropeanOption c{0, OptionKind::call, 100.0, kHorizon, 1.0};
  const mcr::detail::OptionTerms t(c, kAsset.vol, kRate, 0.0);
  EXPECT_TRUE(t.intrinsic);
  EXPECT_EQ(mcr::detail::intrinsic_value(t, 112.5), 12.5);
  EXPECT_EQ(mcr::detail::intrinsic_value(t, 87.5), 0.0);
  // Zero vol too, with the strike discounted.
  const mcr::detail::OptionTerms flat(c, 0.0, kRate, 0.5);
  EXPECT_TRUE(flat.intrinsic);
  EXPECT_NEAR(mcr::detail::intrinsic_value(flat, 100.0), 100.0 * -std::expm1(-kRate * 0.5), 1e-13);
}

// ---------------------------------------------------------------- kernel

TEST(Options, BatchKernelMatchesTheOnePathReferenceBitForBit) {
  const auto book = mixed_book();
  constexpr std::uint64_t kPaths = 1'000;
  std::vector<double> pnl(kPaths), prices(3);
  mcr::simulate_pnl(book.model, book.pf, 7, 0, kPaths, pnl);
  for (std::uint64_t i = 0; i < kPaths; ++i) {
    book.model.terminal_prices(7, i, prices);
    ASSERT_TRUE(same_bits(pnl[i], mcr::portfolio_pnl(book.model, book.pf, prices))) << i;
  }
}

TEST(Options, NoOptionsKeepsTheLinearBits) {
  // An empty option list and a rate change nothing for a linear book.
  const auto book = mixed_book();
  mcr::Portfolio linear{book.pf.quantity};
  mcr::Portfolio with_rate{book.pf.quantity, {}, 0.07};
  std::vector<double> a(5'000), b(5'000);
  mcr::simulate_pnl(book.model, linear, 3, 0, a.size(), a);
  mcr::simulate_pnl(book.model, with_rate, 3, 0, b.size(), b);
  EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(double)), 0);
}

TEST(Options, ResultsDoNotDependOnThreadsOrChunks) {
  const auto book = mixed_book();
  const double conf[] = {0.99, 0.999};
  mcr::ThreadPool pool(3);
  for (bool is : {false, true}) {
    mcr::RiskOptions opt;
    opt.importance_sampling = is;
    opt.shift_mixture = is;
    const auto one = mcr::simulate_risk(book.model, book.pf, 100'000, 5, conf, nullptr, opt);
    const auto many = mcr::simulate_risk(book.model, book.pf, 100'000, 5, conf, &pool, opt);
    for (std::size_t k = 0; k < 2; ++k) {
      EXPECT_TRUE(same_bits(one.tails[k].var, many.tails[k].var)) << is;
      EXPECT_TRUE(same_bits(one.tails[k].cvar, many.tails[k].cvar)) << is;
    }
  }
}

// ---------------------------------------------------------------- vs exact

TEST(Options, AnalyticBookWithoutOptionsIsTheLognormalClosedForm) {
  for (double q : {100.0, -100.0})
    for (double c : {0.99, 0.999}) {
      const auto want = mcr::analytic::single_asset_tail_risk(kAsset, q, kHorizon, c);
      const auto got =
          mcr::analytic::one_asset_book_tail_risk(kAsset, mcr::Portfolio{{q}}, kHorizon, c);
      EXPECT_NEAR(got.var, want.var, 1e-12 * want.var);
      EXPECT_NEAR(got.cvar, want.cvar, 1e-12 * want.cvar);
    }
}

TEST(Options, PlainVarAndCvarMatchExactValues) {
  // 4M paths. Relative standard deviations over 20 seeds: at most 0.2% at 99%
  // and 0.4% at 99.9% (the 1:1 straddle); checked to 1% and 2%.
  const auto model = one_asset_model();
  const double conf[] = {0.99, 0.999};
  mcr::ThreadPool pool(4);
  for (const auto& book : one_asset_books()) {
    const auto r = mcr::simulate_risk(model, book.pf, 4'000'000, 11, conf, &pool);
    const double tol[] = {0.01, 0.02};
    for (std::size_t k = 0; k < 2; ++k) {
      const auto exact =
          mcr::analytic::one_asset_book_tail_risk(kAsset, book.pf, kHorizon, conf[k]);
      EXPECT_NEAR(r.tails[k].var, exact.var, tol[k] * exact.var) << book.name << " " << conf[k];
      EXPECT_NEAR(r.tails[k].cvar, exact.cvar, tol[k] * exact.cvar) << book.name << " " << conf[k];
    }
  }
}

TEST(Options, ImportanceSamplingMatchesExactValuesDeepInTheTail) {
  // A mixture of shifts with 400k paths at 99.9% and 99.99%. Relative standard
  // deviations over 20 seeds are at most 0.05%, except the 1:1 straddle's VaR
  // at 99.9%, 0.43%: its falls hold 1% of that tail, just under the design
  // points' mass cut, so only the defensive component samples them. Checked
  // to 2%.
  const auto model = one_asset_model();
  const double conf[] = {0.999, 0.9999};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  opt.shift_mixture = true;
  for (const auto& book : one_asset_books()) {
    const auto r = mcr::simulate_risk(model, book.pf, 400'000, 12, conf, nullptr, opt);
    for (std::size_t k = 0; k < 2; ++k) {
      const auto exact =
          mcr::analytic::one_asset_book_tail_risk(kAsset, book.pf, kHorizon, conf[k]);
      EXPECT_NEAR(r.tails[k].var, exact.var, 0.02 * exact.var) << book.name << " " << conf[k];
      EXPECT_NEAR(r.tails[k].cvar, exact.cvar, 0.02 * exact.cvar) << book.name << " " << conf[k];
    }
  }
}

// ---------------------------------------------------------------- shifts

TEST(Options, StraddleHasDesignPointsOnBothSides) {
  const auto model = one_asset_model();
  const auto pf = balanced_straddle();
  const double level = mcr::analytic::one_asset_book_tail_risk(kAsset, pf, kHorizon, 0.999).var;
  const auto points = mcr::loss_design_points(model, pf, level);
  ASSERT_EQ(points.size(), 2u);
  const mcr::detail::PnlSurface g(model, pf);
  std::vector<double> grad(1);
  bool down = false, up = false;
  for (const auto& p : points) {
    (p[0] < 0.0 ? down : up) = true;
    EXPECT_NEAR(g(p, grad), -level, 1e-9 * level);
  }
  EXPECT_TRUE(down && up);
  // The exact roots of the loss.
  const mcr::analytic::OneAssetBookLoss loss(kAsset, pf, kHorizon);
  const auto tail = mcr::analytic::detail::above(loss, level);
  ASSERT_EQ(tail.size(), 2u);
  EXPECT_NEAR(std::min(points[0][0], points[1][0]), tail[0].hi, 1e-9);
  EXPECT_NEAR(std::max(points[0][0], points[1][0]), tail[1].lo, 1e-9);
}

TEST(Options, LossShiftFollowsTheDelta) {
  // A long call loses when the asset falls; a short call when it rises.
  const auto model = one_asset_model();
  for (double n : {100.0, -100.0}) {
    const mcr::Portfolio pf{{0.0}, {{0, OptionKind::call, 100.0, 0.25, n}}, kRate};
    const auto shift = mcr::loss_shift(model, pf, 3.0);
    EXPECT_NEAR(shift.shift[0], n > 0 ? -3.0 : 3.0, 1e-12) << n;
  }
}

TEST(Options, MixtureBeatsTheSingleShiftOnAStraddle) {
  // 60 runs of 20000 paths at 99.9%. The single shift samples one side of the
  // straddle's losses and almost never the other, which holds half the tail;
  // the mixture covers both. Measured RMS errors: 116 and 2.4.
  const auto model = one_asset_model();
  const auto pf = balanced_straddle();
  const double conf[] = {0.999};
  const double exact = mcr::analytic::one_asset_book_tail_risk(kAsset, pf, kHorizon, 0.999).var;
  constexpr int kRuns = 60;
  double sq[2] = {0.0, 0.0};
  for (int mixed = 0; mixed < 2; ++mixed)
    for (int k = 0; k < kRuns; ++k) {
      mcr::RiskOptions opt;
      opt.importance_sampling = true;
      opt.shift_mixture = mixed == 1;
      const auto r = mcr::simulate_risk(model, pf, 20'000, 900 + static_cast<std::uint64_t>(k),
                                        conf, nullptr, opt);
      const double e = r.tails[0].var - exact;
      sq[mixed] += e * e;
    }
  std::printf("straddle VaR RMS error: single shift %.3g, mixture %.3g\n",
              std::sqrt(sq[0] / kRuns), std::sqrt(sq[1] / kRuns));
  EXPECT_GT(std::sqrt(sq[0] / sq[1]), 10.0);
}

// ---------------------------------------------------------------- validation

TEST(Options, RejectsBadOptions) {
  const auto model = one_asset_model();
  std::vector<double> out(10);
  const auto bad = [&](EuropeanOption o, double rate = kRate) {
    const mcr::Portfolio pf{{0.0}, {o}, rate};
    EXPECT_THROW(mcr::simulate_pnl(model, pf, 1, 0, 10, out), std::invalid_argument);
    EXPECT_THROW((void)mcr::loss_shift(model, pf, 1.0), std::invalid_argument);
    const double prices[] = {100.0};
    EXPECT_THROW((void)mcr::portfolio_pnl(model, pf, prices), std::invalid_argument);
  };
  bad({1, OptionKind::call, 100.0, 1.0, 1.0});                   // no asset 1
  bad({0, OptionKind::call, 0.0, 1.0, 1.0});                     // zero strike
  bad({0, OptionKind::call, -5.0, 1.0, 1.0});
  bad({0, OptionKind::call, std::nan(""), 1.0, 1.0});
  bad({0, OptionKind::call, 100.0, 0.5 * kHorizon, 1.0});        // expires before the horizon
  bad({0, OptionKind::call, 100.0, INFINITY, 1.0});
  bad({0, OptionKind::put, 100.0, 1.0, std::nan("")});           // quantity
  bad({0, OptionKind::put, 100.0, 1.0, 1.0}, std::nan(""));      // rate
  const double two[] = {100.0, 100.0};
  EXPECT_THROW((void)mcr::portfolio_pnl(model, mcr::Portfolio{{1.0}}, two), std::invalid_argument);
}
