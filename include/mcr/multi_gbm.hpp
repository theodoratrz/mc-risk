#pragma once
// Correlated multi-asset GBM over a single horizon, and linear-portfolio P&L.
//
// Each asset follows dS_k = mu_k S_k dt + sigma_k S_k dW_k with corr(dW_i, dW_j) =
// rho_ij. Terminal prices are sampled exactly in one step:
//   S_k(h) = S_k(0) exp((mu_k - sigma_k^2/2) h + sigma_k sqrt(h) (L z)_k),
// with L the Cholesky factor of rho and z ~ N(0, I) drawn from PhiloxRng(seed, path).
// The output for a path is a pure function of (seed, path), as everywhere else.
//
// mu is the real-world drift: risk is measured under the physical measure, not the
// pricing measure.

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

struct Portfolio {
  std::vector<double> quantity;  // units held per asset; negative = short
};

namespace detail {

inline void check_pnl_args(const CorrelatedGbm& model, const Portfolio& pf, std::uint64_t first,
                           std::uint64_t last, std::size_t out_size, std::uint64_t per_index,
                           const char* who) {
  if (pf.quantity.size() != model.size())
    throw std::invalid_argument(std::string(who) + ": portfolio size does not match model");
  if (last < first || out_size != per_index * (last - first))
    throw std::invalid_argument(std::string(who) + ": output size does not match path range");
}

// out[j * Stride] = sum_k q_k (S_k[j] - S_k(0)) for j < m, prices in SoA layout.
// Stride is a template parameter: as a runtime value it slowed the antithetic
// path markedly (measured).
template <std::size_t Stride>
inline void batch_pnl(const CorrelatedGbm& model, const Portfolio& pf,
                      std::span<const double> prices, std::size_t m, double* out) noexcept {
  double pnl[kBatch];
  for (std::size_t j = 0; j < m; ++j) pnl[j] = 0.0;
  for (std::size_t k = 0; k < model.size(); ++k) {
    const double q = pf.quantity[k];
    const double s0 = model.assets()[k].spot;
    const double* sk = &prices[k * kBatch];
    for (std::size_t j = 0; j < m; ++j) pnl[j] = math::muladd(q, sk[j] - s0, pnl[j]);
  }
  for (std::size_t j = 0; j < m; ++j) out[j * Stride] = pnl[j];
}

}  // namespace detail

// out[i - first] = P&L of path i = sum_k q_k (S_k(h) - S_k(0)), undiscounted
// (horizons for risk are days to weeks). Every value depends only on (seed, i), so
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
  std::vector<double> prices(model.size() * kBatch);
  for (std::uint64_t i = first; i < last;) {
    const auto m = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    model.terminal_prices_batch(seed, i, prices);
    detail::batch_pnl<1>(model, pf, prices, m, &out[static_cast<std::size_t>(i - first)]);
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
  std::vector<double> w(model.size() * kBatch);
  std::vector<double> prices(model.size() * kBatch);
  for (std::uint64_t i = first; i < last;) {
    const auto m = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    double* dst = &out[static_cast<std::size_t>(2 * (i - first))];
    model.correlated_normals_batch(seed, i, w);
    model.prices_from_normals(w, false, prices);
    detail::batch_pnl<2>(model, pf, prices, m, dst);
    model.prices_from_normals(w, true, prices);
    detail::batch_pnl<2>(model, pf, prices, m, dst + 1);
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
// a_k = dP&L/dw_k = q_k S_k(0) e^{drift_k} vol_k (drift and vol terms over the
// horizon), the P&L gradient in z is v = L^T a and theta = -sd v / |v|. For a
// one-asset portfolio, and to first order for any linear one, the event "loss
// beyond the alpha-quantile" is {v . z / |v| <= -Phi^-1(alpha)}, so sd =
// Phi^-1(alpha) centres the shifted paths on the VaR. A portfolio with no
// sensitivity (v = 0) gets no shift.
[[nodiscard]] inline MeanShift loss_shift(const CorrelatedGbm& model, const Portfolio& pf,
                                          double sd) {
  if (pf.quantity.size() != model.size())
    throw std::invalid_argument("loss_shift: portfolio size does not match model");
  if (!std::isfinite(sd)) throw std::invalid_argument("loss_shift: shift must be finite");
  const std::size_t n = model.size();
  const Matrix& l = model.cholesky_factor();
  std::vector<double> a(n), v(n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    const Asset& s = model.assets()[k];
    a[k] = pf.quantity[k] * s.spot * math::exp(gbm_drift_term(s.drift, s.vol, model.horizon())) *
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
    detail::batch_pnl<1>(model, pf, prices, m, &pnl[at]);
    for (std::size_t j = 0; j < m; ++j) weight[at + j] = math::exp(log_w[j]);
    i += m;
  }
}

}  // namespace mcr
