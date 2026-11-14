#pragma once
// Closed-form ground truth for the risk engine, in the same role as
// black_scholes.hpp for the pricer. Nothing here is used by the simulation itself.

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"

namespace mcr::analytic {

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
