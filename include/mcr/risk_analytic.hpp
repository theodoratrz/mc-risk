#pragma once
// Closed-form ground truth for the risk engine, in the same role as
// black_scholes.hpp for the pricer. Nothing here is used by the simulation itself.

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/normal.hpp"

namespace mcr::analytic {

[[nodiscard]] inline double norm_pdf(double x) noexcept {
  return std::exp(-0.5 * x * x) * (std::numbers::inv_sqrtpi / std::numbers::sqrt2);
}

// norm_inv lives in mcr/normal.hpp (the simulation uses it to size the
// importance-sampling shift); it is part of this namespace too.
using mcr::norm_inv;

struct TailRiskExact {
  double var;   // positive = loss
  double cvar;
};

// Exact VaR and CVaR (expected shortfall) of one GBM asset held in `quantity`
// units over `horizon`, at confidence alpha. With m = (mu - sigma^2/2)h and
// s = sigma sqrt(h), S(h) = S0 exp(m + s Z) and E[S(h) 1{Z <= z}] = S0 e^{mu h} Phi(z - s).
//   long  (q > 0): losses come from low Z;  z = Phi^{-1}(1 - alpha)
//     VaR  = q S0 (1 - e^{m + s z})
//     CVaR = q S0 (1 - e^{mu h} Phi(z - s) / (1 - alpha))
//   short (q < 0): losses come from high Z; z = Phi^{-1}(alpha)
//     VaR  = |q| S0 (e^{m + s z} - 1)
//     CVaR = |q| S0 (e^{mu h} Phi(s - z) / (1 - alpha) - 1)
[[nodiscard]] inline TailRiskExact single_asset_tail_risk(const Asset& a, double quantity,
                                                          double horizon, double confidence) {
  if (!(confidence > 0.0 && confidence < 1.0))
    throw std::invalid_argument("single_asset_tail_risk: confidence must be in (0, 1)");
  const double m = gbm_drift_term(a.drift, a.vol, horizon);
  const double s = gbm_vol_term(a.vol, horizon);
  const double tail = 1.0 - confidence;
  const double growth = std::exp(a.drift * horizon);
  if (quantity > 0.0) {
    const double z = norm_inv(tail);
    return {quantity * a.spot * -std::expm1(m + s * z),
            quantity * a.spot * (1.0 - growth * bs::norm_cdf(z - s) / tail)};
  }
  if (quantity < 0.0) {
    const double z = norm_inv(confidence);
    const double units = -quantity;
    return {units * a.spot * std::expm1(m + s * z),
            units * a.spot * (growth * bs::norm_cdf(s - z) / tail - 1.0)};
  }
  return {0.0, 0.0};
}

// E[P&L] = sum_k q_k S_k (e^{mu_k h} - 1).
[[nodiscard]] inline double pnl_mean(const std::vector<Asset>& assets, const Portfolio& pf,
                                     double horizon) {
  double m = 0.0;
  for (std::size_t k = 0; k < assets.size(); ++k)
    m += pf.quantity[k] * assets[k].spot * std::expm1(assets[k].drift * horizon);
  return m;
}

// Exact covariance of two GBM terminal prices:
//   Cov(S_i(h), S_j(h)) = S_i S_j e^{(mu_i + mu_j) h} (e^{rho sigma_i sigma_j h} - 1).
// expm1 keeps it accurate for short horizons.
[[nodiscard]] inline double price_covariance(const Asset& a, const Asset& b, double rho,
                                             double horizon) {
  return a.spot * b.spot * std::exp((a.drift + b.drift) * horizon) *
         std::expm1(rho * a.vol * b.vol * horizon);
}

// Exact Var[P&L] = q^T C q with C the price covariance above.
[[nodiscard]] inline double pnl_variance(const std::vector<Asset>& assets,
                                         const Matrix& correlation, const Portfolio& pf,
                                         double horizon) {
  const std::size_t n = assets.size();
  if (pf.quantity.size() != n || correlation.rows() != n || correlation.cols() != n)
    throw std::invalid_argument("pnl_variance: size mismatch");
  double v = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      v += pf.quantity[i] * pf.quantity[j] *
           price_covariance(assets[i], assets[j], correlation(i, j), horizon);
  return v;
}

// Delta-normal approximation w^T Sigma w h, with value weights w_k = q_k S_k and
// Sigma_ij = rho_ij sigma_i sigma_j. pnl_variance converges to this as h -> 0.
[[nodiscard]] inline double delta_normal_variance(const std::vector<Asset>& assets,
                                                  const Matrix& correlation,
                                                  const Portfolio& pf, double horizon) {
  const std::size_t n = assets.size();
  if (pf.quantity.size() != n || correlation.rows() != n || correlation.cols() != n)
    throw std::invalid_argument("delta_normal_variance: size mismatch");
  double v = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      v += (pf.quantity[i] * assets[i].spot) * (pf.quantity[j] * assets[j].spot) *
           correlation(i, j) * assets[i].vol * assets[j].vol;
  return v * horizon;
}

}  // namespace mcr::analytic
