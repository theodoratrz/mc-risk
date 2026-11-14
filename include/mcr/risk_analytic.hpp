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

namespace mcr::analytic {

[[nodiscard]] inline double norm_pdf(double x) noexcept {
  return std::exp(-0.5 * x * x) * (std::numbers::inv_sqrtpi / std::numbers::sqrt2);
}

// Inverse standard normal CDF, Wichura's AS241 (PPND16), relative accuracy about
// 1e-16. Returns -inf at 0, +inf at 1, NaN outside [0, 1]. For p > 0.5 the
// algorithm works with 1 - p, which is exact in double for p >= 0.5.
[[nodiscard]] inline double norm_inv(double p) noexcept {
  if (!(p >= 0.0 && p <= 1.0)) return std::numeric_limits<double>::quiet_NaN();
  if (p == 0.0) return -std::numeric_limits<double>::infinity();
  if (p == 1.0) return std::numeric_limits<double>::infinity();

  const double q = p - 0.5;
  if (std::abs(q) <= 0.425) {
    const double r = 0.180625 - q * q;
    return q *
           (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r +
                 6.7265770927008700853e+4) * r + 4.5921953931549871457e+4) * r +
               1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r +
             1.3314166789178437745e+2) * r + 3.3871328727963666080e+0) /
           (((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r +
                 3.9307895800092710610e+4) * r + 2.1213794301586595867e+4) * r +
               5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r +
             4.2313330701600911252e+1) * r + 1.0);
  }

  double r = std::sqrt(-std::log(q < 0.0 ? p : 1.0 - p));
  double x;
  if (r <= 5.0) {
    r -= 1.6;
    x = (((((((7.74545014278341407640e-4 * r + 2.27238449892691845833e-2) * r +
              2.41780725177450611770e-1) * r + 1.27045825245236838258e+0) * r +
            3.64784832476320460504e+0) * r + 5.76949722146069140550e+0) * r +
          4.63033784615654529590e+0) * r + 1.42343711074968357734e+0) /
        (((((((1.05075007164441684324e-9 * r + 5.47593808499534494600e-4) * r +
              1.51986665636164571966e-2) * r + 1.48103976427480074590e-1) * r +
            6.89767334985100004550e-1) * r + 1.67638483018380384940e+0) * r +
          2.05319162663775882187e+0) * r + 1.0);
  } else {
    r -= 5.0;
    x = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r +
              1.24266094738807843860e-3) * r + 2.65321895265761230930e-2) * r +
            2.96560571828504891230e-1) * r + 1.78482653991729133580e+0) * r +
          5.46378491116411436990e+0) * r + 6.65790464350110377720e+0) /
        (((((((2.04426310338993978564e-15 * r + 1.42151175831644588870e-7) * r +
              1.84631831751005468180e-5) * r + 7.86869131145613259100e-4) * r +
            1.48753612908506148525e-2) * r + 1.36929880922735805310e-1) * r +
          5.99832206555887937690e-1) * r + 1.0);
  }
  return q < 0.0 ? -x : x;
}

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
