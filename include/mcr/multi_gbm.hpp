#pragma once
// Correlated multi-asset GBM over a single horizon, and the P&L of a portfolio of
// positions in the assets and European options on them.
//
// Each asset follows dS_k = mu_k S_k dt + sigma_k S_k dW_k with corr(dW_i, dW_j) =
// rho_ij. Terminal prices are sampled exactly in one step:
//   S_k(h) = S_k(0) exp((mu_k - sigma_k^2/2) h + sigma_k sqrt(h) (L z)_k),
// with L the Cholesky factor of rho and z ~ N(0, I) drawn from PhiloxRng(seed, path).
// The output for a path is a pure function of (seed, path), as everywhere else.
//
// mu is the real-world drift: risk is measured under the physical measure, not the
// pricing measure. Options are revalued at the horizon with Black-Scholes, at the
// portfolio's rate and the asset's own vol: the model has no vol risk, so an
// option's P&L comes from its asset's move and the passage of time.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mcr/fastmath.hpp"
#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/parallel.hpp"
#include "mcr/philox.hpp"
#include "mcr/thread_pool.hpp"

namespace mcr {

struct Asset {
  double spot;
  double drift;  // real-world mu, annualised
  double vol;    // annualised sigma
};

class CorrelatedGbm {
 public:
  // Throws std::invalid_argument on: no assets, correlation size mismatch,
  // non-unit diagonal, |rho_ij| > 1, rho not symmetric or not positive definite,
  // spot <= 0, vol < 0, horizon <= 0, or non-finite inputs.
  CorrelatedGbm(std::vector<Asset> assets, const Matrix& correlation, double horizon)
      : assets_(std::move(assets)), chol_(validated_cholesky(assets_, correlation)),
        horizon_(horizon) {
    if (!(horizon > 0.0) || !std::isfinite(horizon))
      throw std::invalid_argument("CorrelatedGbm: horizon must be positive and finite");
    drift_term_.reserve(assets_.size());
    vol_term_.reserve(assets_.size());
    for (const Asset& a : assets_) {
      drift_term_.push_back(gbm_drift_term(a.drift, a.vol, horizon_));
      vol_term_.push_back(gbm_vol_term(a.vol, horizon_));
    }
  }

  [[nodiscard]] std::size_t size() const noexcept { return assets_.size(); }
  [[nodiscard]] const std::vector<Asset>& assets() const noexcept { return assets_; }
  [[nodiscard]] const Matrix& cholesky_factor() const noexcept { return chol_; }
  [[nodiscard]] double horizon() const noexcept { return horizon_; }

  // Terminal prices of the kBatch paths [first, first + kBatch) as a structure
  // of arrays: out[k * kBatch + j] is asset k on path first + j. `out` must have
  // size() * kBatch elements. Each path gets exactly the values terminal_prices
  // gives it; this computes them a stage at a time across the batch. Callers
  // that need fewer paths ignore the rest: fixed trip counts vectorise better
  // than skipping a few dozen paths once per 16384-path chunk would save.
  void terminal_prices_batch(std::uint64_t seed, std::uint64_t first,
                             std::span<double> out) const noexcept {
    correlated_normals_batch(seed, first, out);
    // In place, not through prices_from_normals: going through it (aliased
    // input, sign flag) measured 14% slower on 10 assets.
    for (std::size_t k = 0; k < assets_.size(); ++k) {
      double* sk = &out[k * kBatch];
      for (std::size_t j = 0; j < kBatch; ++j)
        sk[j] = gbm_step(assets_[k].spot, drift_term_[k], vol_term_[k], sk[j]);
    }
  }

  // The correlated normals w = L z of the kBatch paths [first, first + kBatch),
  // in the same layout: out[k * kBatch + j] is w_k of path first + j.
  void correlated_normals_batch(std::uint64_t seed, std::uint64_t first,
                                std::span<double> out) const noexcept {
    const std::size_t na = assets_.size();
    // Normals: block b of each path's stream gives z_{2b} (cos) and z_{2b+1} (sin).
    std::uint64_t lo[kBatch];
    std::uint64_t hi[kBatch];
    for (std::size_t k = 0; k < na; k += 2) {
      philox_blocks<kBatch>(seed, first, k / 2, lo, hi);
      double* zc = &out[k * kBatch];
      if (k + 1 < na) {
        double* zs = &out[(k + 1) * kBatch];
        for (std::size_t j = 0; j < kBatch; ++j) {
          const double r = box_muller_radius(to_unit_open0(lo[j]));
          const math::SinCos a = box_muller_angle(to_unit(hi[j]));
          zc[j] = r * a.cos;
          zs[j] = r * a.sin;
        }
      } else {
        for (std::size_t j = 0; j < kBatch; ++j)
          zc[j] = box_muller_radius(to_unit_open0(lo[j])) * box_muller_angle(to_unit(hi[j])).cos;
      }
    }
    correlate_in_place(out);
  }

  // Terminal prices from correlated normals w (layout as above), or from -w with
  // `negate`; `out` must not overlap `w`. -w is the antithetic path exactly: the
  // correlation product is sign-symmetric bit for bit (round-to-nearest is, and
  // fma(l, -z, -x) = -fma(l, z, x)), so -(L z) = L (-z).
  void prices_from_normals(std::span<const double> w, bool negate,
                           std::span<double> out) const noexcept {
    for (std::size_t k = 0; k < assets_.size(); ++k) {
      const double* wk = &w[k * kBatch];
      double* sk = &out[k * kBatch];
      if (negate) {
        for (std::size_t j = 0; j < kBatch; ++j)
          sk[j] = gbm_step(assets_[k].spot, drift_term_[k], vol_term_[k], -wk[j]);
      } else {
        for (std::size_t j = 0; j < kBatch; ++j)
          sk[j] = gbm_step(assets_[k].spot, drift_term_[k], vol_term_[k], wk[j]);
      }
    }
  }

  // Terminal prices of path `path`, one path at a time (the reference the batch
  // kernel is tested against). `out` must have size() elements.
  void terminal_prices(std::uint64_t seed, std::uint64_t path,
                       std::span<double> out) const noexcept {
    const std::size_t n = assets_.size();
    PhiloxRng rng(seed, path);
    for (std::size_t k = 0; k < n; ++k) out[k] = rng.normal();
    // out <- L z in place. Row k reads only z_0..z_k, so going from the last row
    // up, every entry it reads is still an untouched z.
    for (std::size_t k = n; k-- > 0;) {
      double x = 0.0;
      for (std::size_t j = 0; j <= k; ++j) x = math::muladd(chol_(k, j), out[j], x);
      out[k] = x;
    }
    for (std::size_t k = 0; k < n; ++k)
      out[k] = gbm_step(assets_[k].spot, drift_term_[k], vol_term_[k], out[k]);
  }

 private:
  // z <- L z for a batch in SoA layout, in place, last row first (row k reads
  // rows 0..k only). Each (row k, path) sum runs over i = 0..k in order from
  // 0.0, as in terminal_prices; the inner loop runs across the batch. Register
  // blocking (several rows per pass over z) would save about 7% of a 50-asset
  // path at best, measured; not worth the code.
  void correlate_in_place(std::span<double> z) const noexcept {
    double x[kBatch];
    for (std::size_t k = assets_.size(); k-- > 0;) {
      for (std::size_t j = 0; j < kBatch; ++j) x[j] = 0.0;
      for (std::size_t i = 0; i <= k; ++i) {
        const double l = chol_(k, i);
        const double* zi = &z[i * kBatch];
        for (std::size_t j = 0; j < kBatch; ++j) x[j] = math::muladd(l, zi[j], x[j]);
      }
      for (std::size_t j = 0; j < kBatch; ++j) z[k * kBatch + j] = x[j];
    }
  }

  static Matrix validated_cholesky(const std::vector<Asset>& assets, const Matrix& rho) {
    const std::size_t n = assets.size();
    if (n == 0) throw std::invalid_argument("CorrelatedGbm: no assets");
    if (rho.rows() != n || rho.cols() != n)
      throw std::invalid_argument("CorrelatedGbm: correlation size does not match assets");
    for (const Asset& a : assets) {
      if (!(a.spot > 0.0) || !std::isfinite(a.spot))
        throw std::invalid_argument("CorrelatedGbm: spot must be positive and finite");
      if (!(a.vol >= 0.0) || !std::isfinite(a.vol))
        throw std::invalid_argument("CorrelatedGbm: vol must be non-negative and finite");
      if (!std::isfinite(a.drift))
        throw std::invalid_argument("CorrelatedGbm: drift must be finite");
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (rho(i, i) != 1.0)
        throw std::invalid_argument("CorrelatedGbm: correlation diagonal must be 1");
      for (std::size_t j = 0; j < n; ++j)
        if (!(std::abs(rho(i, j)) <= 1.0))
          throw std::invalid_argument("CorrelatedGbm: correlation entries must be in [-1, 1]");
    }
    return cholesky(rho);  // checks symmetry and positive definiteness
  }

  std::vector<Asset> assets_;
  Matrix chol_;
  double horizon_;
  std::vector<double> drift_term_;
  std::vector<double> vol_term_;
};

enum class OptionKind { call, put };

// A European option on one unit of an asset, revalued at the horizon.
struct EuropeanOption {
  std::size_t asset = 0;          // index into the model's assets
  OptionKind kind = OptionKind::call;
  double strike = 0.0;
  double expiry = 0.0;            // years from now, at least the model's horizon
  double quantity = 0.0;          // contracts held; negative = written (short)
};

struct Portfolio {
  std::vector<double> quantity;            // units held per asset; negative = short
  std::vector<EuropeanOption> options = {};
  double rate = 0.0;  // continuously compounded, for revaluing the options
};

namespace detail {

// One option's Black-Scholes value as a function of its asset's price s, with
// everything that does not depend on s worked out once. Written in sign form,
//   c (s Phi(c d1) - K e^{-r tau} Phi(c d2)),  c = +1 call, -1 put,
// so calls and puts share one branch-free expression. With no time or no vol
// left (tau = 0 or sigma = 0) the value is the discounted intrinsic value,
// max(c (s - K e^{-r tau}), 0).
struct OptionTerms {
  std::size_t asset;
  double quantity;
  double sign;         // c
  double log_strike;   // ln K
  double drift;        // (r + sigma^2 / 2) tau
  double sd;           // sigma sqrt(tau)
  double inv_sd;       // 1 / sd
  double disc_strike;  // K e^{-r tau}
  bool intrinsic;      // tau = 0 or sigma = 0
  double value0;       // value today, at the spot price and the full expiry

  OptionTerms(const EuropeanOption& o, double vol, double rate, double tau)
      : asset(o.asset), quantity(o.quantity), sign(o.kind == OptionKind::call ? 1.0 : -1.0),
        log_strike(math::log(o.strike)), drift((rate + 0.5 * vol * vol) * tau),
        sd(vol * std::sqrt(tau)), inv_sd(1.0 / sd),
        disc_strike(o.strike * math::exp(-rate * tau)), intrinsic(!(sd > 0.0)), value0(0.0) {}
};

[[nodiscard]] MCR_HD inline double option_value(const OptionTerms& o, double s) noexcept {
  const double d1 = (math::log(s) - o.log_strike + o.drift) * o.inv_sd;
  const double d2 = d1 - o.sd;
  return o.sign * (s * math::norm_cdf(o.sign * d1) - o.disc_strike * math::norm_cdf(o.sign * d2));
}

[[nodiscard]] MCR_HD inline double intrinsic_value(const OptionTerms& o, double s) noexcept {
  return std::max(o.sign * (s - o.disc_strike), 0.0);
}

// dValue/ds: c Phi(c d1), or c (or 0) at expiry.
[[nodiscard]] inline double option_delta(const OptionTerms& o, double s) noexcept {
  if (o.intrinsic) return o.sign * (s - o.disc_strike) > 0.0 ? o.sign : 0.0;
  const double d1 = (math::log(s) - o.log_strike + o.drift) * o.inv_sd;
  return o.sign * math::norm_cdf(o.sign * d1);
}

// Throws std::invalid_argument for a portfolio that does not fit the model.
inline void check_portfolio(const CorrelatedGbm& model, const Portfolio& pf, const char* who) {
  const std::string w(who);
  if (pf.quantity.size() != model.size())
    throw std::invalid_argument(w + ": portfolio size does not match model");
  if (!std::isfinite(pf.rate)) throw std::invalid_argument(w + ": rate must be finite");
  for (const EuropeanOption& o : pf.options) {
    if (o.asset >= model.size()) throw std::invalid_argument(w + ": option on a missing asset");
    if (!(o.strike > 0.0) || !std::isfinite(o.strike))
      throw std::invalid_argument(w + ": option strike must be positive and finite");
    if (!(o.expiry >= model.horizon()) || !std::isfinite(o.expiry))
      throw std::invalid_argument(w + ": option must expire at or after the horizon");
    if (!std::isfinite(o.quantity))
      throw std::invalid_argument(w + ": option quantity must be finite");
  }
}

// Everything the P&L of a path needs besides its prices, built once per call.
struct PnlTerms {
  std::vector<double> quantity;
  std::vector<double> spot;
  std::vector<OptionTerms> options;

  PnlTerms(const CorrelatedGbm& model, const Portfolio& pf) : quantity(pf.quantity) {
    for (const Asset& a : model.assets()) spot.push_back(a.spot);
    for (const EuropeanOption& o : pf.options) {
      const double vol = model.assets()[o.asset].vol;
      OptionTerms now(o, vol, pf.rate, o.expiry);
      options.emplace_back(o, vol, pf.rate, o.expiry - model.horizon());
      const double s0 = model.assets()[o.asset].spot;
      options.back().value0 = now.intrinsic ? intrinsic_value(now, s0) : option_value(now, s0);
    }
  }
};

inline void check_pnl_args(const CorrelatedGbm& model, const Portfolio& pf, std::uint64_t first,
                           std::uint64_t last, std::size_t out_size, std::uint64_t per_index,
                           const char* who) {
  check_portfolio(model, pf, who);
  if (last < first || out_size != per_index * (last - first))
    throw std::invalid_argument(std::string(who) + ": output size does not match path range");
}

// out[j * Stride] = P&L of the path with prices[k * kBatch + j] for j < m:
// sum_k q_k (S_k - S_k(0)), then sum_o n_o (V_o(S) - V_o(0)) over the options,
// in that order. Stride is a template parameter: as a runtime value it slowed
// the antithetic path markedly (measured).
template <std::size_t Stride>
inline void batch_pnl(const PnlTerms& t, std::span<const double> prices, std::size_t m,
                      double* out) noexcept {
  double pnl[kBatch];
  for (std::size_t j = 0; j < m; ++j) pnl[j] = 0.0;
  for (std::size_t k = 0; k < t.quantity.size(); ++k) {
    const double q = t.quantity[k];
    const double s0 = t.spot[k];
    const double* sk = &prices[k * kBatch];
    for (std::size_t j = 0; j < m; ++j) pnl[j] = math::muladd(q, sk[j] - s0, pnl[j]);
  }
  for (const OptionTerms& o : t.options) {
    const double* sk = &prices[o.asset * kBatch];
    double v[kBatch];
    if (o.intrinsic) {
      for (std::size_t j = 0; j < kBatch; ++j) v[j] = intrinsic_value(o, sk[j]);
    } else {
      for (std::size_t j = 0; j < kBatch; ++j) v[j] = option_value(o, sk[j]);
    }
    for (std::size_t j = 0; j < m; ++j) pnl[j] = math::muladd(o.quantity, v[j] - o.value0, pnl[j]);
  }
  for (std::size_t j = 0; j < m; ++j) out[j * Stride] = pnl[j];
}

}  // namespace detail

// The P&L of one path given its terminal prices (size() of them): what
// simulate_pnl computes for a path, to the bit.
[[nodiscard]] inline double portfolio_pnl(const CorrelatedGbm& model, const Portfolio& pf,
                                          std::span<const double> prices) {
  detail::check_portfolio(model, pf, "portfolio_pnl");
  if (prices.size() != model.size())
    throw std::invalid_argument("portfolio_pnl: one price per asset");
  const detail::PnlTerms t(model, pf);
  double pnl = 0.0;
  for (std::size_t k = 0; k < t.quantity.size(); ++k)
    pnl = math::muladd(t.quantity[k], prices[k] - t.spot[k], pnl);
  for (const detail::OptionTerms& o : t.options) {
    const double s = prices[o.asset];
    const double v = o.intrinsic ? detail::intrinsic_value(o, s) : detail::option_value(o, s);
    pnl = math::muladd(o.quantity, v - o.value0, pnl);
  }
  return pnl;
}

// out[i - first] = P&L of path i: sum_k q_k (S_k(h) - S_k(0)) plus, for each
// option, n (V(h) - V(0)), V(h) its Black-Scholes value at the horizon; not
// discounted (horizons for risk are days to weeks). portfolio_pnl gives the
// same value for one path's prices. Every value depends only on (seed, i), so
// with a pool the threads fill disjoint slices of `out` and produce the same bits.
inline void simulate_pnl(const CorrelatedGbm& model, const Portfolio& pf, std::uint64_t seed,
                         std::uint64_t first, std::uint64_t last, std::span<double> out,
                         ThreadPool* pool = nullptr) {
  detail::check_pnl_args(model, pf, first, last, out.size(), 1, "simulate_pnl");
  if (pool != nullptr) {
    for_each_chunk(pool, last - first, [&](std::uint64_t, PathRange r) {
      simulate_pnl(model, pf, seed, first + r.first, first + r.last,
                   out.subspan(static_cast<std::size_t>(r.first),
                               static_cast<std::size_t>(r.last - r.first)));
    });
    return;
  }
  const detail::PnlTerms terms(model, pf);
  std::vector<double> prices(model.size() * kBatch);
  for (std::uint64_t i = first; i < last;) {
    const auto m = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    model.terminal_prices_batch(seed, i, prices);
    detail::batch_pnl<1>(terms, prices, m, &out[static_cast<std::size_t>(i - first)]);
    i += m;
  }
}

// Antithetic P&L for pairs [first, last): pair i uses the normals z of Philox
// stream i for out[2 (i - first)], the same P&L simulate_pnl gives path i, and
// -z for out[2 (i - first) + 1]. The second path reuses the first one's random
// numbers, Box-Muller and correlation product, so a pair costs little more
// than one path on many assets. `out` has 2 (last - first) elements.
inline void simulate_pnl_antithetic(const CorrelatedGbm& model, const Portfolio& pf,
                                    std::uint64_t seed, std::uint64_t first, std::uint64_t last,
                                    std::span<double> out, ThreadPool* pool = nullptr) {
  detail::check_pnl_args(model, pf, first, last, out.size(), 2, "simulate_pnl_antithetic");
  if (pool != nullptr) {
    for_each_chunk(pool, last - first, [&](std::uint64_t, PathRange r) {
      simulate_pnl_antithetic(model, pf, seed, first + r.first, first + r.last,
                              out.subspan(static_cast<std::size_t>(2 * r.first),
                                          static_cast<std::size_t>(2 * (r.last - r.first))));
    });
    return;
  }
  const detail::PnlTerms terms(model, pf);
  std::vector<double> w(model.size() * kBatch);
  std::vector<double> prices(model.size() * kBatch);
  for (std::uint64_t i = first; i < last;) {
    const auto m = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    double* dst = &out[static_cast<std::size_t>(2 * (i - first))];
    model.correlated_normals_batch(seed, i, w);
    model.prices_from_normals(w, false, prices);
    detail::batch_pnl<2>(terms, prices, m, dst);
    model.prices_from_normals(w, true, prices);
    detail::batch_pnl<2>(terms, prices, m, dst + 1);
    i += m;
  }
}

// ------------------------------------------------------------ importance sampling
//
// A mean shift of the normals: each path draws z' = z + theta instead of z, so
// z' ~ N(theta, I), and carries the likelihood ratio of N(0, I) to N(theta, I),
//   W = exp(-theta . z' + |theta|^2 / 2) = exp(-theta . z - |theta|^2 / 2),
// with z the unshifted normals. E[W f(z')] = E[f(z)] for any f, so weighted
// averages over shifted paths estimate the unshifted distribution. Pointing
// theta toward losses puts many more paths in the tail, each with a small weight.
//
// The kernel works on w = L z, not z, so both terms are mapped there once:
//   w' = w + L theta,   theta . z = (L^-T theta) . w.
struct MeanShift {
  std::vector<double> shift;  // L theta, added to each path's correlated normals
  std::vector<double> tilt;   // -L^-T theta: log W = tilt . w - half_norm_sq
  double half_norm_sq = 0.0;  // |theta|^2 / 2

  MeanShift() = default;

  // Throws std::invalid_argument if theta's size does not match the model or
  // it is not finite.
  MeanShift(const CorrelatedGbm& model, std::span<const double> theta) {
    const std::size_t n = model.size();
    if (theta.size() != n)
      throw std::invalid_argument("MeanShift: theta size does not match model");
    const Matrix& l = model.cholesky_factor();
    shift.assign(n, 0.0);
    tilt.assign(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      if (!std::isfinite(theta[k])) throw std::invalid_argument("MeanShift: theta must be finite");
      for (std::size_t i = 0; i <= k; ++i) shift[k] += l(k, i) * theta[i];
      half_norm_sq += 0.5 * theta[k] * theta[k];
    }
    // L^T eta = theta by back substitution (L^T is upper triangular).
    for (std::size_t k = n; k-- > 0;) {
      double x = theta[k];
      for (std::size_t i = k + 1; i < n; ++i) x -= l(i, k) * tilt[i];
      tilt[k] = x / l(k, k);
    }
    for (double& t : tilt) t = -t;
  }
};

// A shift of `sd` standard deviations toward losses, along the direction in
// which the portfolio's P&L falls fastest at z = 0. With value sensitivities
// a_k = dP&L/dw_k = e_k S_k(0) e^{drift_k} vol_k (drift and vol terms over the
// horizon), e_k = q_k plus the deltas n_o Delta_o of the options on asset k at
// that price, the P&L gradient in z is v = L^T a and theta = -sd v / |v|. For a
// one-asset portfolio, and to first order for any linear one, the event "loss
// beyond the alpha-quantile" is {v . z / |v| <= -Phi^-1(alpha)}, so sd =
// Phi^-1(alpha) centres the shifted paths on the VaR. A portfolio with no
// sensitivity (v = 0) gets no shift.
[[nodiscard]] inline MeanShift loss_shift(const CorrelatedGbm& model, const Portfolio& pf,
                                          double sd) {
  detail::check_portfolio(model, pf, "loss_shift");
  if (!std::isfinite(sd)) throw std::invalid_argument("loss_shift: shift must be finite");
  const std::size_t n = model.size();
  const Matrix& l = model.cholesky_factor();
  std::vector<double> exposure = pf.quantity;
  if (!pf.options.empty()) {
    const detail::PnlTerms t(model, pf);
    for (const detail::OptionTerms& o : t.options) {
      const Asset& s = model.assets()[o.asset];
      const double price = s.spot * math::exp(gbm_drift_term(s.drift, s.vol, model.horizon()));
      exposure[o.asset] += o.quantity * detail::option_delta(o, price);
    }
  }
  std::vector<double> a(n), v(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    const Asset& s = model.assets()[k];
    a[k] = exposure[k] * s.spot * math::exp(gbm_drift_term(s.drift, s.vol, model.horizon())) *
           gbm_vol_term(s.vol, model.horizon());
  }
  double norm_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t k = i; k < n; ++k) v[i] += l(k, i) * a[k];
    norm_sq += v[i] * v[i];
  }
  if (norm_sq > 0.0) {
    const double scale = -sd / std::sqrt(norm_sq);
    for (double& x : v) x *= scale;
  }
  return MeanShift(model, v);
}

// P&L and likelihood-ratio weight of paths [first, last) under `ms`: pnl[i -
// first] is the P&L of path i with normals z + theta, weight[i - first] its W.
// Both are pure functions of (seed, i, ms), so with a pool the threads fill
// disjoint slices and produce the same bits. A zero shift gives simulate_pnl's
// values and weights of exactly 1.
inline void simulate_pnl_shifted(const CorrelatedGbm& model, const Portfolio& pf,
                                 const MeanShift& ms, std::uint64_t seed, std::uint64_t first,
                                 std::uint64_t last, std::span<double> pnl,
                                 std::span<double> weight, ThreadPool* pool = nullptr) {
  detail::check_pnl_args(model, pf, first, last, pnl.size(), 1, "simulate_pnl_shifted");
  if (weight.size() != pnl.size())
    throw std::invalid_argument("simulate_pnl_shifted: weight size does not match P&L size");
  if (ms.shift.size() != model.size() || ms.tilt.size() != model.size())
    throw std::invalid_argument("simulate_pnl_shifted: shift size does not match model");
  if (pool != nullptr) {
    for_each_chunk(pool, last - first, [&](std::uint64_t, PathRange r) {
      const auto off = static_cast<std::size_t>(r.first);
      const auto len = static_cast<std::size_t>(r.last - r.first);
      simulate_pnl_shifted(model, pf, ms, seed, first + r.first, first + r.last,
                           pnl.subspan(off, len), weight.subspan(off, len));
    });
    return;
  }
  const std::size_t na = model.size();
  const detail::PnlTerms terms(model, pf);
  std::vector<double> w(na * kBatch);
  std::vector<double> prices(na * kBatch);
  double log_w[kBatch];
  for (std::uint64_t i = first; i < last;) {
    const auto m = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    const auto at = static_cast<std::size_t>(i - first);
    model.correlated_normals_batch(seed, i, w);
    for (std::size_t j = 0; j < kBatch; ++j) log_w[j] = -ms.half_norm_sq;
    for (std::size_t k = 0; k < na; ++k) {
      const double t = ms.tilt[k];
      const double s = ms.shift[k];
      double* wk = &w[k * kBatch];
      for (std::size_t j = 0; j < kBatch; ++j) {
        log_w[j] = math::muladd(t, wk[j], log_w[j]);
        wk[j] += s;
      }
    }
    model.prices_from_normals(w, false, prices);
    detail::batch_pnl<1>(terms, prices, m, &pnl[at]);
    for (std::size_t j = 0; j < m; ++j) weight[at + j] = math::exp(log_w[j]);
    i += m;
  }
}

// ------------------------------------------------------------ mixture of shifts
//
// One shift serves a loss region with one nearest point. Short positions make
// the P&L concave in z, and their losses come from any one asset jumping up: the
// loss region then has several nearest points ("design points"), and a single
// shift between them reaches none. A mixture draws each path's shift from
// several components and weights it by the whole mixture density (the balance
// heuristic of multiple importance sampling):
//   W = phi(z') / sum_k p_k phi(z' - theta_k) = 1 / sum_k p_k exp(theta_k . z' - |theta_k|^2 / 2),
// which is unbiased and bounded by 1 / p_k wherever component k dominates.
class ShiftMixture {
 public:
  ShiftMixture() = default;

  // Throws std::invalid_argument if there are no components, more than
  // kMaxComponents, sizes differ, or a weight is not positive and finite.
  // Weights are normalised to probabilities.
  ShiftMixture(std::vector<MeanShift> components, std::vector<double> weights)
      : components_(std::move(components)) {
    const std::size_t k = components_.size();
    if (k == 0 || k > kMaxComponents)
      throw std::invalid_argument("ShiftMixture: need 1 to 64 components");
    if (weights.size() != k) throw std::invalid_argument("ShiftMixture: one weight per component");
    double total = 0.0;
    for (double w : weights) {
      if (!(w > 0.0) || !std::isfinite(w))
        throw std::invalid_argument("ShiftMixture: weights must be positive and finite");
      total += w;
    }
    for (const MeanShift& c : components_)
      if (c.shift.size() != components_[0].shift.size() || c.tilt.size() != c.shift.size())
        throw std::invalid_argument("ShiftMixture: components differ in size");
    double cum = 0.0;
    const std::size_t na = components_[0].shift.size();
    for (std::size_t i = 0; i < k; ++i) {
      prob_.push_back(weights[i] / total);
      cum += prob_.back();
      cumulative_.push_back(i + 1 == k ? 1.0 : cum);
      log_prob_minus_half_.push_back(math::log(prob_.back()) - components_[i].half_norm_sq);
      for (std::size_t a = 0; a < na; ++a) {
        shift_table_.push_back(components_[i].shift[a]);
        eta_table_.push_back(-components_[i].tilt[a]);
      }
    }
  }

  static constexpr std::size_t kMaxComponents = 64;

  [[nodiscard]] std::size_t size() const noexcept { return components_.size(); }
  [[nodiscard]] const std::vector<MeanShift>& components() const noexcept { return components_; }
  [[nodiscard]] const std::vector<double>& probabilities() const noexcept { return prob_; }
  // Component for a uniform u in [0, 1): the number of cumulative
  // probabilities at or below u (branch-free, so it vectorises).
  [[nodiscard]] std::size_t pick(double u) const noexcept {
    std::size_t c = 0;
    for (std::size_t k = 0; k + 1 < cumulative_.size(); ++k) c += u >= cumulative_[k];
    return c;
  }
  // Cumulative probabilities, the last exactly 1; pick(u) counts the others
  // at or below u.
  [[nodiscard]] const std::vector<double>& cumulative() const noexcept { return cumulative_; }
  // shift_table()[c * assets + k] = component c's shift of w_k; eta_table()
  // likewise holds L^-T theta_c (so theta_c . z' = eta_c . w').
  [[nodiscard]] const std::vector<double>& shift_table() const noexcept { return shift_table_; }
  [[nodiscard]] const std::vector<double>& eta_table() const noexcept { return eta_table_; }
  // log p_k - |theta_k|^2 / 2
  [[nodiscard]] double log_prob_minus_half(std::size_t k) const noexcept {
    return log_prob_minus_half_[k];
  }

 private:
  std::vector<MeanShift> components_;
  std::vector<double> prob_;
  std::vector<double> cumulative_;
  std::vector<double> log_prob_minus_half_;
  std::vector<double> shift_table_;
  std::vector<double> eta_table_;
};

namespace detail {

// One batch [i, i + kBatch) of the mixture kernel; outputs for the first m
// paths. w and prices hold size() * kBatch values, a holds mix.size() * kBatch.
// Optionally also the shifted correlated normals, w_out[j * size() + k] = w'_k
// of path i + j, and each component's share of the mixture density at the
// path, resp_out[j * mix.size() + c] (what a cross-entropy update needs).
inline void mixture_batch(const CorrelatedGbm& model, const PnlTerms& terms,
                          const ShiftMixture& mix, std::uint64_t seed, std::uint64_t i,
                          std::size_t m,
                          std::span<double> w, std::span<double> prices, std::span<double> a,
                          double* pnl, double* weight, double* w_out, double* resp_out) noexcept {
  const std::size_t na = model.size();
  const std::size_t nk = mix.size();
  const double* shifts = mix.shift_table().data();
  const double* etas = mix.eta_table().data();
  std::uint64_t lo[kBatch];
  std::uint64_t hi[kBatch];
  std::size_t comp[kBatch];
  model.correlated_normals_batch(seed, i, w);
  philox_blocks<kBatch>(seed, i, (na + 1) / 2, lo, hi);
  for (std::size_t j = 0; j < kBatch; ++j) comp[j] = mix.pick(to_unit(lo[j])) * na;
  for (std::size_t k = 0; k < na; ++k) {
    double* wk = &w[k * kBatch];
    for (std::size_t j = 0; j < kBatch; ++j) wk[j] += shifts[comp[j] + k];
  }
  // a_c = log p_c + theta_c . z' - |theta_c|^2 / 2, with theta_c . z' = eta_c . w'.
  for (std::size_t c = 0; c < nk; ++c) {
    double* ac = &a[c * kBatch];
    const double start = mix.log_prob_minus_half(c);
    for (std::size_t j = 0; j < kBatch; ++j) ac[j] = start;
    for (std::size_t k = 0; k < na; ++k) {
      const double e = etas[c * na + k];
      const double* wk = &w[k * kBatch];
      for (std::size_t j = 0; j < kBatch; ++j) ac[j] = math::muladd(e, wk[j], ac[j]);
    }
  }
  if (w_out != nullptr)
    for (std::size_t j = 0; j < m; ++j)
      for (std::size_t k = 0; k < na; ++k) w_out[j * na + k] = w[k * kBatch + j];
  model.prices_from_normals(w, false, prices);
  batch_pnl<1>(terms, prices, m, pnl);
  // W = exp(-logsumexp_c a_c), with the largest term factored out; each loop
  // runs across the batch.
  double top[kBatch];
  double sum[kBatch];
  for (std::size_t j = 0; j < kBatch; ++j) top[j] = a[j];
  for (std::size_t c = 1; c < nk; ++c)
    for (std::size_t j = 0; j < kBatch; ++j) top[j] = std::max(top[j], a[c * kBatch + j]);
  for (std::size_t j = 0; j < kBatch; ++j) sum[j] = 0.0;
  for (std::size_t c = 0; c < nk; ++c) {
    double* ac = &a[c * kBatch];
    for (std::size_t j = 0; j < kBatch; ++j) {
      ac[j] = math::exp(ac[j] - top[j]);
      sum[j] += ac[j];
    }
  }
  for (std::size_t j = 0; j < m; ++j) weight[j] = math::exp(-(top[j] + math::log(sum[j])));
  if (resp_out != nullptr)
    for (std::size_t j = 0; j < m; ++j)
      for (std::size_t c = 0; c < nk; ++c) resp_out[j * nk + c] = a[c * kBatch + j] / sum[j];
}

}  // namespace detail

// P&L and balance-heuristic weight of paths [first, last) under a mixture. Path
// i picks its component from block (size() + 1) / 2 of its own Philox stream,
// the first one the normals leave unused, so everything is still a pure
// function of (seed, i, mixture). A one-component mixture gives exactly
// simulate_pnl_shifted's values and weights for that component.
inline void simulate_pnl_shifted(const CorrelatedGbm& model, const Portfolio& pf,
                                 const ShiftMixture& mix, std::uint64_t seed, std::uint64_t first,
                                 std::uint64_t last, std::span<double> pnl,
                                 std::span<double> weight, ThreadPool* pool = nullptr) {
  if (mix.size() == 0) throw std::invalid_argument("simulate_pnl_shifted: empty mixture");
  if (mix.size() == 1) {
    simulate_pnl_shifted(model, pf, mix.components()[0], seed, first, last, pnl, weight, pool);
    return;
  }
  detail::check_pnl_args(model, pf, first, last, pnl.size(), 1, "simulate_pnl_shifted");
  if (weight.size() != pnl.size())
    throw std::invalid_argument("simulate_pnl_shifted: weight size does not match P&L size");
  if (mix.components()[0].shift.size() != model.size())
    throw std::invalid_argument("simulate_pnl_shifted: shift size does not match model");
  if (pool != nullptr) {
    for_each_chunk(pool, last - first, [&](std::uint64_t, PathRange r) {
      const auto off = static_cast<std::size_t>(r.first);
      const auto len = static_cast<std::size_t>(r.last - r.first);
      simulate_pnl_shifted(model, pf, mix, seed, first + r.first, first + r.last,
                           pnl.subspan(off, len), weight.subspan(off, len));
    });
    return;
  }
  const detail::PnlTerms terms(model, pf);
  std::vector<double> w(model.size() * kBatch);
  std::vector<double> prices(model.size() * kBatch);
  std::vector<double> a(mix.size() * kBatch);
  for (std::uint64_t i = first; i < last;) {
    const auto m = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    const auto at = static_cast<std::size_t>(i - first);
    detail::mixture_batch(model, terms, mix, seed, i, m, w, prices, a, &pnl[at], &weight[at],
                          nullptr, nullptr);
    i += m;
  }
}

namespace detail {

// The P&L as a function of the independent normals z, and its gradient in z:
//   g(z) = sum_k q_k S_k (e^{d_k + s_k w_k} - 1)
//          + sum_o n_o (V_o(S_k e^{d_k + s_k w_k}) - V_o(0)),  w = L z,
//   dg/dz = L^T b,  b_k = (q_k + sum_{o on k} n_o Delta_o) S_k s_k e^{d_k + s_k w_k}.
// math::exp keeps the design points, and so the mixture, platform-independent.
class PnlSurface {
 public:
  PnlSurface(const CorrelatedGbm& model, const Portfolio& pf)
      : model_(model), pf_(pf), terms_(model, pf) {
    for (const Asset& a : model.assets()) {
      drift_.push_back(gbm_drift_term(a.drift, a.vol, model.horizon()));
      vol_.push_back(gbm_vol_term(a.vol, model.horizon()));
    }
  }

  double operator()(std::span<const double> z, std::span<double> grad) const {
    const std::size_t n = model_.size();
    const Matrix& l = model_.cholesky_factor();
    std::vector<double> b(n), growth(n);
    double g = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
      double w = 0.0;
      for (std::size_t i = 0; i <= k; ++i) w += l(k, i) * z[i];
      const double e = math::exp(drift_[k] + vol_[k] * w);
      const double value = pf_.quantity[k] * model_.assets()[k].spot;
      g += value * (e - 1.0);
      b[k] = value * vol_[k] * e;
      growth[k] = e;
    }
    for (const OptionTerms& o : terms_.options) {
      const double s = model_.assets()[o.asset].spot * growth[o.asset];
      const double v = o.intrinsic ? intrinsic_value(o, s) : option_value(o, s);
      g += o.quantity * (v - o.value0);
      b[o.asset] += o.quantity * option_delta(o, s) * s * vol_[o.asset];
    }
    for (std::size_t i = 0; i < n; ++i) {
      double x = 0.0;
      for (std::size_t k = i; k < n; ++k) x += l(k, i) * b[k];
      grad[i] = x;
    }
    return g;
  }

 private:
  const CorrelatedGbm& model_;
  const Portfolio& pf_;
  PnlTerms terms_;
  std::vector<double> drift_;
  std::vector<double> vol_;
};

inline double norm_sq(std::span<const double> v) {
  double s = 0.0;
  for (double x : v) s += x * x;
  return s;
}

}  // namespace detail

// How a shift mixture is built and fitted (loss_shift_mixture, fit_shift_mixture).
struct MixtureFit {
  // Design points kept, nearest first (not counting the defensive component).
  std::size_t max_components = 16;
  // Design points whose asymptotic tail mass phi(beta) / beta is below this
  // fraction of the nearest one's are dropped.
  double min_mass = 0.01;
  // Probability of an unshifted component. It bounds every weight by
  // 1 / defensive, so a loss direction the other components miss costs
  // efficiency instead of blowing up the variance or biasing the estimate.
  double defensive = 0.1;
  // Cross-entropy updates move each component only along its own direction
  // (a 1-D mean), rather than to the full mean vector of its tail paths, which
  // in many dimensions is mostly pilot noise.
  bool radial = true;
  int cross_entropy_steps = 2;
};

// Design points of the loss region {P&L <= -loss_level}: its locally nearest
// points to the origin in z, where the tail probability concentrates. Searched
// from the P&L gradient's direction and from each position's own loss direction
// (the z-direction that moves its asset's w_k alone, signed so the position
// loses; both signs for an asset with options on it, which can lose either way,
// as a short straddle does). Each start is followed along its ray to the surface, then refined by
// the Hasofer-Lind-Rackwitz-Fiessler iteration (kept only if it converges to a
// nearer surface point). Points closer than 5% of their size merge, and points
// with an asymptotic tail mass phi(beta) / beta under min_mass of the largest
// one's are dropped, as are those past max_components. Returns them nearest
// first; empty if loss_level <= 0 or no start reaches the surface within 12 sd.
[[nodiscard]] inline std::vector<std::vector<double>> loss_design_points(
    const CorrelatedGbm& model, const Portfolio& pf, double loss_level,
    std::size_t max_components = 16, double min_mass = 0.01) {
  detail::check_portfolio(model, pf, "loss_design_points");
  if (!(loss_level > 0.0) || !std::isfinite(loss_level)) return {};
  const std::size_t n = model.size();
  const Matrix& l = model.cholesky_factor();
  const detail::PnlSurface g(model, pf);
  std::vector<double> grad(n);

  std::vector<std::vector<double>> starts;
  bool has_gradient = false;
  {
    std::vector<double> zero(n, 0.0);
    (void)g(zero, grad);
    const double norm = std::sqrt(detail::norm_sq(grad));
    if (norm > 0.0) {
      for (double& x : grad) x = -x / norm;
      starts.push_back(grad);
      has_gradient = true;
    }
  }
  std::vector<char> has_options(n, 0);
  for (const EuropeanOption& o : pf.options) has_options[o.asset] = 1;
  for (std::size_t k = 0; k < n; ++k) {
    if (pf.quantity[k] == 0.0 && !has_options[k]) continue;
    // Row k of L: unit length, moves w_k by 1 per unit.
    const double sign = pf.quantity[k] > 0.0 ? -1.0 : 1.0;
    for (double dir : {sign, -sign}) {
      std::vector<double> u(n, 0.0);
      for (std::size_t i = 0; i <= k; ++i) u[i] = dir * l(k, i);
      starts.push_back(std::move(u));
      if (!has_options[k]) break;
    }
  }

  struct Point {
    std::vector<double> z;
    double beta;
    bool from_gradient;
  };
  std::vector<Point> found;
  std::vector<double> z(n), next(n);
  for (const auto& u : starts) {
    // First crossing of P&L = -loss_level along the ray, then bisection.
    auto at = [&](double r) {
      for (std::size_t i = 0; i < n; ++i) z[i] = r * u[i];
      return g(z, grad) + loss_level;
    };
    constexpr double kStep = 0.25, kMax = 12.0;
    double r0 = 0.0, r1 = kStep;
    while (r1 <= kMax && at(r1) > 0.0) {
      r0 = r1;
      r1 += kStep;
    }
    if (r1 > kMax) continue;
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (r0 + r1);
      (at(mid) > 0.0 ? r0 : r1) = mid;
    }
    (void)at(r1);
    std::vector<double> ray = z;
    const double ray_beta = std::sqrt(detail::norm_sq(ray));

    // HL-RF: z <- ((grad . z - h) / |grad|^2) grad, with h = P&L + loss_level.
    bool converged = false;
    for (int it = 0; it < 100 && !converged; ++it) {
      const double h = g(z, grad) + loss_level;
      const double gg = detail::norm_sq(grad);
      if (!(gg > 0.0)) break;
      double gz = 0.0;
      for (std::size_t i = 0; i < n; ++i) gz += grad[i] * z[i];
      const double scale = (gz - h) / gg;
      double step = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        next[i] = scale * grad[i];
        step += (next[i] - z[i]) * (next[i] - z[i]);
      }
      z.swap(next);
      converged = step <= 1e-24 * std::max(1.0, detail::norm_sq(z));
    }
    const double h = g(z, grad) + loss_level;
    const double beta = std::sqrt(detail::norm_sq(z));
    const bool better = converged && std::abs(h) <= 1e-9 * loss_level && beta <= ray_beta;
    const bool from_gradient = found.empty() && &u == &starts.front() && has_gradient;
    found.push_back(better ? Point{z, beta, from_gradient}
                           : Point{std::move(ray), ray_beta, from_gradient});
  }
  if (found.empty()) return {};

  std::stable_sort(found.begin(), found.end(),
                   [](const Point& a, const Point& b) { return a.beta < b.beta; });
  auto mass = [](double beta) {  // phi(beta) / beta, up to a constant
    return math::exp(-0.5 * beta * beta) / std::max(beta, 1.0);
  };
  const double top = mass(found[0].beta);
  std::vector<std::vector<double>> out;
  // The gradient start's point is always kept: when the cap cuts off many
  // similar directions (a large short basket), it is the one component that
  // covers all of them at once.
  std::vector<double> gradient_point;
  for (const Point& p : found)
    if (p.from_gradient) gradient_point = p.z;
  for (const Point& p : found) {
    if (out.size() == max_components || mass(p.beta) < min_mass * top) break;
    bool duplicate = false;
    for (const auto& q : out) {
      std::vector<double> d(n);
      for (std::size_t i = 0; i < n; ++i) d[i] = p.z[i] - q[i];
      duplicate = duplicate || std::sqrt(detail::norm_sq(d)) <
                                   0.05 * (p.beta + std::sqrt(detail::norm_sq(q)));
    }
    if (!duplicate) out.push_back(p.z);
  }
  if (!gradient_point.empty()) {
    bool kept = false;
    for (const auto& q : out) {
      double d = 0.0;
      for (std::size_t i = 0; i < n; ++i) d += (q[i] - gradient_point[i]) * (q[i] - gradient_point[i]);
      kept = kept || std::sqrt(d) < 0.05 * (std::sqrt(detail::norm_sq(q)) +
                                            std::sqrt(detail::norm_sq(gradient_point)));
    }
    if (!kept) out.push_back(std::move(gradient_point));
  }
  return out;
}

// A mixture with one component per design point at loss_level, each weighted
// by its asymptotic tail mass phi(beta) / beta, after an unshifted component of
// probability fit.defensive (if positive; it is component 0). Without design
// points (no loss that large within 12 sd, or loss_level <= 0) the shifted
// part is the single gradient shift loss_shift(model, pf, fallback_sd).
[[nodiscard]] inline ShiftMixture loss_shift_mixture(const CorrelatedGbm& model,
                                                     const Portfolio& pf, double loss_level,
                                                     double fallback_sd,
                                                     const MixtureFit& fit = {}) {
  if (!(fit.defensive >= 0.0 && fit.defensive < 1.0))
    throw std::invalid_argument("loss_shift_mixture: defensive probability must be in [0, 1)");
  const auto points =
      loss_design_points(model, pf, loss_level, fit.max_components, fit.min_mass);
  std::vector<MeanShift> comps;
  std::vector<double> weights;
  if (points.empty()) {
    comps.push_back(loss_shift(model, pf, fallback_sd));
    weights.push_back(1.0);
  }
  for (const auto& z : points) {
    const double beta = std::sqrt(detail::norm_sq(z));
    comps.emplace_back(model, z);
    weights.push_back(math::exp(-0.5 * beta * beta) / std::max(beta, 1.0));
  }
  // Shifted components share 1 - defensive in proportion to their mass.
  double total = 0.0;
  for (double w : weights) total += w;
  for (double& w : weights) w = (1.0 - fit.defensive) * w / total;
  if (fit.defensive > 0.0) {
    comps.insert(comps.begin(), MeanShift(model, std::vector<double>(model.size(), 0.0)));
    weights.insert(weights.begin(), fit.defensive);
  }
  return ShiftMixture(std::move(comps), std::move(weights));
}

}  // namespace mcr
