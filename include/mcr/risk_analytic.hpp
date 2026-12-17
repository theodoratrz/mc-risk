#pragma once
// Closed-form ground truth for the risk engine, in the same role as
// black_scholes.hpp for the pricer. Nothing here is used by the simulation itself.

#include <algorithm>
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

// VaR and CVaR of a normally distributed P&L with the given mean and standard
// deviation, as positive losses: with z = Phi^{-1}(alpha),
//   VaR  = sd z - mean
//   CVaR = sd phi(z) / (1 - alpha) - mean.
[[nodiscard]] inline TailRiskExact gaussian_tail_risk(double mean, double sd, double confidence) {
  if (!(confidence > 0.0 && confidence < 1.0))
    throw std::invalid_argument("gaussian_tail_risk: confidence must be in (0, 1)");
  if (!(sd >= 0.0) || !std::isfinite(sd) || !std::isfinite(mean))
    throw std::invalid_argument("gaussian_tail_risk: sd must be finite and non-negative");
  const double z = norm_inv(confidence);
  return {sd * z - mean, sd * norm_pdf(z) / (1.0 - confidence) - mean};
}

// Delta-normal (variance-covariance) VaR and CVaR of a linear book: the P&L
// approximated as normal with mean sum_k w_k mu_k h and variance
// delta_normal_variance, w_k = q_k S_k. Exact for a P&L that is linear in
// normal returns; for the engine's lognormal prices it is the h -> 0 limit,
// off by a relative O(sigma sqrt(h)). Books with options are refused: their
// P&L is not linear in the returns.
[[nodiscard]] inline TailRiskExact delta_normal_tail_risk(const std::vector<Asset>& assets,
                                                          const Matrix& correlation,
                                                          const Portfolio& pf, double horizon,
                                                          double confidence) {
  if (!pf.options.empty())
    throw std::invalid_argument("delta_normal_tail_risk: the book must have no options");
  const double var = delta_normal_variance(assets, correlation, pf, horizon);
  double mean = 0.0;
  for (std::size_t k = 0; k < assets.size(); ++k)
    mean += pf.quantity[k] * assets[k].spot * assets[k].drift * horizon;
  return gaussian_tail_risk(mean, std::sqrt(var), confidence);
}

// ---------------------------------------------------------------- options

// Black-Scholes value of one option at price s with tau years left, from
// black_scholes.hpp (libm), not the engine's own math. The discounted intrinsic
// value at tau = 0.
[[nodiscard]] inline double option_value(const EuropeanOption& o, double vol, double rate,
                                         double s, double tau) {
  const bool call = o.kind == OptionKind::call;
  if (!(tau > 0.0) || !(vol > 0.0)) {
    const double k = o.strike * std::exp(-rate * tau);
    return std::max(call ? s - k : k - s, 0.0);
  }
  const bs::Params p{s, o.strike, rate, vol, tau};
  return call ? bs::call(p) : bs::put(p);
}

// The loss of a one-asset book (a position in the asset plus options on it) as
// a function of the normal Z that drives it: S(h) = S0 e^{m + s Z} and
//   L(Z) = -q (S(h) - S0) - sum_o n_o (V_o(S(h), T_o - h) - V_o(S0, T_o)).
class OneAssetBookLoss {
 public:
  OneAssetBookLoss(const Asset& a, const Portfolio& pf, double horizon)
      : a_(a), pf_(pf), h_(horizon), m_(gbm_drift_term(a.drift, a.vol, horizon)),
        s_(gbm_vol_term(a.vol, horizon)) {
    if (pf.quantity.size() != 1) throw std::invalid_argument("OneAssetBookLoss: one asset");
    for (const EuropeanOption& o : pf.options) {
      if (o.asset != 0 || o.expiry < horizon)
        throw std::invalid_argument("OneAssetBookLoss: bad option");
      value0_.push_back(option_value(o, a.vol, pf.rate, a.spot, o.expiry));
    }
  }

  [[nodiscard]] double operator()(double z) const {
    const double price = a_.spot * std::exp(m_ + s_ * z);
    double pnl = pf_.quantity[0] * (price - a_.spot);
    for (std::size_t i = 0; i < pf_.options.size(); ++i) {
      const EuropeanOption& o = pf_.options[i];
      pnl += o.quantity * (option_value(o, a_.vol, pf_.rate, price, o.expiry - h_) - value0_[i]);
    }
    return -pnl;
  }

 private:
  Asset a_;
  Portfolio pf_;
  double h_, m_, s_;
  std::vector<double> value0_;
};

namespace detail {

// P(a < Z < b), without cancellation in either tail.
[[nodiscard]] inline double normal_mass(double a, double b) noexcept {
  return a > 0.0 ? bs::norm_cdf(-a) - bs::norm_cdf(-b) : bs::norm_cdf(b) - bs::norm_cdf(a);
}

struct Interval {
  double lo, hi;
};

// The z-intervals on which f(z) > v, within [-kZ, kZ] (beyond it the normal
// mass is below 1e-32). Roots are bracketed on a grid of step 1/64 and then
// bisected to the last bit, so f must not cross v twice within one grid step.
template <class F>
std::vector<Interval> above(const F& f, double v) {
  constexpr double kZ = 12.0;
  constexpr int kSteps = 24 * 64;
  const auto root = [&](double lo, double hi) {
    const bool lo_above = f(lo) > v;
    for (int i = 0; i < 200; ++i) {
      const double mid = 0.5 * (lo + hi);
      if (mid <= lo || mid >= hi) break;
      ((f(mid) > v) == lo_above ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
  };
  std::vector<Interval> out;
  double prev = -kZ;
  bool in = f(prev) > v;
  double start = in ? -std::numeric_limits<double>::infinity() : 0.0;
  for (int i = 1; i <= kSteps; ++i) {
    const double z = -kZ + 2.0 * kZ * i / kSteps;
    const bool now = f(z) > v;
    if (now != in) {
      const double r = root(prev, z);
      if (now) start = r;
      else out.push_back({start, r});
      in = now;
    }
    prev = z;
  }
  if (in) out.push_back({start, std::numeric_limits<double>::infinity()});
  return out;
}

// integral of f(z) phi(z) over [lo, hi] (infinite ends cut at +-12), by
// 10-point Gauss-Legendre on panels of width at most 1/64.
template <class F>
double integrate_normal(const F& f, double lo, double hi) {
  static constexpr double x[5] = {0.1488743389816312, 0.4333953941292472, 0.6794095682990244,
                                  0.8650633666889845, 0.9739065285171717};
  static constexpr double w[5] = {0.2955242247147529, 0.2692667193099964, 0.2190863625159820,
                                  0.1494513491505806, 0.0666713443086881};
  lo = std::max(lo, -12.0);
  hi = std::min(hi, 12.0);
  if (!(hi > lo)) return 0.0;
  const int panels = std::max(1, static_cast<int>(std::ceil((hi - lo) * 64.0)));
  const double width = (hi - lo) / panels;
  double sum = 0.0;
  for (int p = 0; p < panels; ++p) {
    const double mid = lo + (p + 0.5) * width, half = 0.5 * width;
    for (int i = 0; i < 5; ++i)
      for (double sgn : {-1.0, 1.0}) {
        const double z = mid + sgn * half * x[i];
        sum += w[i] * half * f(z) * norm_pdf(z);
      }
  }
  return sum;
}

}  // namespace detail

// Exact VaR and CVaR of a one-asset book with European options on that asset,
// revalued with Black-Scholes at the horizon. The loss need not be monotone in
// Z (a straddle loses on both sides), so VaR is found by bisection on
//   P(L > v) = sum over the intervals where L > v of their normal mass = 1 - alpha,
// and CVaR = E[L; L > VaR] / (1 - alpha) by quadrature over those intervals.
[[nodiscard]] inline TailRiskExact one_asset_book_tail_risk(const Asset& a, const Portfolio& pf,
                                                            double horizon, double confidence) {
  if (!(confidence > 0.0 && confidence < 1.0))
    throw std::invalid_argument("one_asset_book_tail_risk: confidence must be in (0, 1)");
  const OneAssetBookLoss loss(a, pf, horizon);
  const double tail = 1.0 - confidence;
  const auto exceed = [&](double v) {
    double p = 0.0;
    for (const auto& iv : detail::above(loss, v)) p += detail::normal_mass(iv.lo, iv.hi);
    return p;
  };
  double lo = loss(0.0), hi = lo;  // exceed(lo) >= tail >= exceed(hi)
  for (double z = -12.0; z <= 12.0; z += 1.0 / 64.0) hi = std::max(hi, loss(z));
  lo -= 1.0 + std::abs(lo);
  while (exceed(lo) < tail) lo -= 2.0 * (hi - lo);
  for (int i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    if (mid <= lo || mid >= hi) break;
    (exceed(mid) > tail ? lo : hi) = mid;
  }
  const double var = 0.5 * (lo + hi);
  double tail_loss = 0.0;
  for (const auto& iv : detail::above(loss, var))
    tail_loss += detail::integrate_normal(loss, iv.lo, iv.hi);
  return {var, tail_loss / tail};
}

}  // namespace mcr::analytic
