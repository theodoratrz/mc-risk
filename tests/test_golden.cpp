// Golden values: exact result bits, recorded on Apple ARM64 (Apple Clang 21).
//
// The simulation uses only correctly rounded IEEE operations (+ - * / sqrt and,
// where math::muladd fuses, fma): no libm calls, no compiler-chosen contraction.
// So the bits should depend only on whether muladd fuses, not on the CPU,
// operating system, compiler or optimisation level. CI checks the fused set on
// x86-64 with -march=native and the unfused set on the x86-64 baseline; the
// unfused set was recorded on ARM64 with -DMCR_NO_FMA.

#include <gtest/gtest.h>

#include <cstring>

#include "mcr/fastmath.hpp"
#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"

namespace {

struct Golden {
  double price, std_error;              // price_gbm
  double pnl_mean, pnl_variance;        // simulate_risk moments
  double var99, cvar99;                 // simulate_risk tail at 99%
  double is_var999, is_cvar999;         // importance-sampled tail at 99.9%
  double mix_var999, mix_cvar999;       // shift mixture on a short basket at 99.9%
};

constexpr Golden kFused = {0x1.dddc2f2d082c6p+2, 0x1.9486af35f8812p-6, 0x1.d12197f0238bcp+1,
                           0x1.912d2d2f1d19fp+11, 0x1.13ef1f2431842p+7, 0x1.43164b0273ae4p+7,
                           0x1.7db067748ea8p+7,   0x1.a68e6ec6c38c9p+7,
                           0x1.31b59e99803d8p+9,  0x1.6b7af8d850a3dp+9};
constexpr Golden kUnfused = {0x1.dddc2f2d082c6p+2, 0x1.9486af35f8812p-6, 0x1.d12197f0238b9p+1,
                             0x1.912d2d2f1d19ep+11, 0x1.13ef1f2431842p+7, 0x1.43164b0273ae4p+7,
                             0x1.7db067748ea7fp+7,  0x1.a68e6ec6c38ccp+7,
                             0x1.31b59e99803d1p+9,  0x1.6b7af8d850a4p+9};

void expect_bits(double got, double want, const char* what) {
  EXPECT_EQ(std::memcmp(&got, &want, sizeof got), 0)
      << what << ": got " << std::hexfloat << got << ", recorded " << want;
}

}  // namespace

TEST(Golden, ResultBitsMatchTheRecordedOnes) {
  const Golden& want = mcr::math::kFusedMulAdd ? kFused : kUnfused;

  const mcr::bs::Params p{100.0, 105.0, 0.03, 0.25, 0.75};
  const auto c = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, 300'000, 2024);
  expect_bits(c.price, want.price, "price");
  expect_bits(c.std_error, want.std_error, "std_error");

  mcr::Matrix rho(3, 3);
  const double r[3][3] = {{1.0, 0.6, -0.3}, {0.6, 1.0, 0.2}, {-0.3, 0.2, 1.0}};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) rho(i, j) = r[i][j];
  const mcr::CorrelatedGbm model({{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}, {250.0, 0.08, 0.15}},
                                 rho, 10.0 / 252.0);
  const double conf[] = {0.99};
  const auto rep = mcr::simulate_risk(model, mcr::Portfolio{{10.0, -25.0, 3.0}}, 300'000, 2024, conf);
  expect_bits(rep.pnl.mean(), want.pnl_mean, "pnl mean");
  expect_bits(rep.pnl.variance(), want.pnl_variance, "pnl variance");
  expect_bits(rep.tails[0].var, want.var99, "VaR 99%");
  expect_bits(rep.tails[0].cvar, want.cvar99, "CVaR 99%");

  // Shift, likelihood ratios and the weighted tail use only IEEE operations,
  // muladd, math::exp and math::log, so these are platform-independent too.
  mcr::RiskOptions is;
  is.importance_sampling = true;
  const double deep[] = {0.999};
  const auto tail = mcr::simulate_risk(model, mcr::Portfolio{{10.0, -25.0, 3.0}}, 300'000, 2024,
                                       deep, nullptr, is);
  expect_bits(tail.tails[0].var, want.is_var999, "importance-sampled VaR 99.9%");
  expect_bits(tail.tails[0].cvar, want.is_cvar999, "importance-sampled CVaR 99.9%");

  // Shift mixture (pilot, design points, cross-entropy, balance-heuristic
  // weights) on a short basket over a year: the defensive component and one
  // per asset.
  const mcr::CorrelatedGbm basket({{100.0, 0.05, 0.6}, {90.0, 0.04, 0.6}, {110.0, 0.05, 0.55}},
                                  mcr::Matrix::identity(3), 1.0);
  is.shift_mixture = true;
  const auto mixed = mcr::simulate_risk(basket, mcr::Portfolio{{-1.0, -1.1, -0.9}}, 300'000, 2024,
                                        deep, nullptr, is);
  EXPECT_EQ(mixed.shift_components, 4u);
  expect_bits(mixed.tails[0].var, want.mix_var999, "shift-mixture VaR 99.9%");
  expect_bits(mixed.tails[0].cvar, want.mix_cvar999, "shift-mixture CVaR 99.9%");
}

namespace {

struct OptionGolden {
  double var99, cvar99;            // plain, at 99%
  double mix_var999, mix_cvar999;  // shift mixture, at 99.9%
};

constexpr OptionGolden kOptionsFused = {0x1.d8c2a86ede879p+8, 0x1.1dc0d6e816a43p+9,
                                         0x1.58ef704c9647bp+9, 0x1.8286e7f9c5a14p+9};
constexpr OptionGolden kOptionsUnfused = {0x1.d8c2a86ede875p+8, 0x1.1dc0d6e816a44p+9,
                                           0x1.58ef704c96475p+9, 0x1.8286e7f9c5a13p+9};

}  // namespace

TEST(Golden, OptionBookBitsMatchTheRecordedOnes) {
  // The option kernel adds math::log and math::norm_cdf, also built from IEEE
  // operations and muladd only. Calls and puts on two of three assets, one
  // expiring at the horizon, and a short straddle that loses both ways.
  const OptionGolden& want = mcr::math::kFusedMulAdd ? kOptionsFused : kOptionsUnfused;
  mcr::Matrix rho(3, 3);
  const double r[3][3] = {{1.0, 0.6, -0.3}, {0.6, 1.0, 0.2}, {-0.3, 0.2, 1.0}};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) rho(i, j) = r[i][j];
  const double h = 10.0 / 252.0;
  const mcr::CorrelatedGbm model({{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}, {250.0, 0.08, 0.15}},
                                 rho, h);
  using K = mcr::OptionKind;
  const mcr::Portfolio pf{{10.0, 0.0, -3.0},
                          {{0, K::call, 100.0, 0.25, -40.0},
                           {0, K::put, 100.0, 0.25, -50.0},
                           {1, K::put, 40.0, h, -50.0},
                           {2, K::call, 260.0, 1.0, 20.0}},
                          0.03};
  const double conf[] = {0.99};
  const auto plain = mcr::simulate_risk(model, pf, 300'000, 2024, conf);
  expect_bits(plain.tails[0].var, want.var99, "options VaR 99%");
  expect_bits(plain.tails[0].cvar, want.cvar99, "options CVaR 99%");

  mcr::RiskOptions is;
  is.importance_sampling = true;
  is.shift_mixture = true;
  const double deep[] = {0.999};
  const auto mixed = mcr::simulate_risk(model, pf, 300'000, 2024, deep, nullptr, is);
  expect_bits(mixed.tails[0].var, want.mix_var999, "options shift-mixture VaR 99.9%");
  expect_bits(mixed.tails[0].cvar, want.mix_cvar999, "options shift-mixture CVaR 99.9%");
}
