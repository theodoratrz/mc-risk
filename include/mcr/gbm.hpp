#pragma once
// Single-asset GBM Monte Carlo pricer for European payoffs.
// Path i draws from Philox stream i, and the reduction over paths is chunked in a
// fixed order (mcr/parallel.hpp), so the result depends only on (seed, n_paths):
// it is bit-identical with or without a thread pool, for any pool size.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <stdexcept>

#include "mcr/black_scholes.hpp"
#include "mcr/fastmath.hpp"
#include "mcr/moments.hpp"
#include "mcr/parallel.hpp"
#include "mcr/philox.hpp"
#include "mcr/thread_pool.hpp"

namespace mcr {

template <class P>
concept Payoff = requires(const P p, double terminal_spot) {
  { p(terminal_spot) } -> std::convertible_to<double>;
};

struct CallPayoff {
  double strike;
  constexpr double operator()(double s) const noexcept { return std::max(s - strike, 0.0); }
};

struct PutPayoff {
  double strike;
  constexpr double operator()(double s) const noexcept { return std::max(strike - s, 0.0); }
};

struct McResult {
  double price;
  double std_error;
  std::uint64_t paths;    // payoff evaluations
  std::uint64_t samples;  // independent samples: paths, or antithetic pairs
  double cv_beta = 0.0;   // control-variate coefficient, if one was used
};

// Variance reduction for price_gbm; the two can be combined. With neither, the
// estimator is the plain mean of discounted payoffs.
struct McOptions {
  // Pairs each normal z with -z: sample k is the mean of the discounted payoffs
  // at z_k and -z_k, z_k from Philox stream k. n_paths counts payoff
  // evaluations and must be even; the n_paths / 2 pairs are the independent
  // samples the standard error is computed from. Halves the random numbers and
  // Box-Muller work per payoff, and cancels the odd part of the payoff in z.
  bool antithetic = false;
  // Control variate X = discounted terminal spot, whose risk-neutral
  // expectation is exactly the initial spot. Price = mean(Y) - b (mean(X) - S0),
  // with b = cov(X, Y) / var(X) estimated from the same samples (bias O(1/n));
  // the standard error is that of the regression residual, n - 2 degrees of
  // freedom.
  bool control_variate = false;
};

// Exact GBM step S(t) = S(0) exp((mu - sigma^2/2) t + sigma sqrt(t) z), split into
// three helpers. Every engine goes through these, so the same inputs give the
// same floating-point operations (fused exactly where math::muladd fuses) and a
// one-asset path is bit-identical across engines.
[[nodiscard]] inline double gbm_drift_term(double mu, double vol, double t) noexcept {
  return (mu - 0.5 * vol * vol) * t;
}
[[nodiscard]] inline double gbm_vol_term(double vol, double t) noexcept {
  return vol * std::sqrt(t);
}
[[nodiscard]] MCR_HD inline double gbm_step(double spot, double drift_term, double vol_term,
                                            double z) noexcept {
  return spot * math::exp(math::muladd(vol_term, z, drift_term));
}

// Paths are simulated in batches of kBatch, one stage at a time over the whole
// batch (structure of arrays): random blocks, then Box-Muller, then exp, then
// payoffs. Each stage's iterations are independent, so the CPU overlaps paths
// instead of waiting on one path's dependency chain. A path's value is the same
// as PhiloxRng(seed, path).normal() fed through gbm_step.
inline constexpr std::size_t kBatch = 64;

// Standard normals of the kBatch paths [first, first + kBatch): the first
// Box-Muller output of block 0 of each path's stream, as PhiloxRng::normal gives.
inline void gbm_normals(std::uint64_t seed, std::uint64_t first, double* z) noexcept {
  std::uint64_t lo[kBatch];
  std::uint64_t hi[kBatch];
  philox_blocks<kBatch>(seed, first, 0, lo, hi);  // all kBatch streams; the extra are unused
  for (std::size_t j = 0; j < kBatch; ++j)
    z[j] = box_muller_radius(to_unit_open0(lo[j])) * box_muller_angle(to_unit(hi[j])).cos;
}

// Terminal spots of the kBatch paths [first, first + kBatch) into out[0, kBatch).
// Always the whole batch: fixed trip counts vectorise, and callers that need
// fewer paths ignore the rest.
inline void gbm_terminal_spots(double spot, double drift_term, double vol_term,
                               std::uint64_t seed, std::uint64_t first, double* out) noexcept {
  gbm_normals(seed, first, out);
  for (std::size_t j = 0; j < kBatch; ++j) out[j] = gbm_step(spot, drift_term, vol_term, out[j]);
}

struct GbmTerms {
  double spot;
  double drift;
  double diffusion;
  double disc;

  explicit GbmTerms(const bs::Params& m)
      : spot(m.spot), drift(gbm_drift_term(m.rate, m.vol, m.expiry)),
        diffusion(gbm_vol_term(m.vol, m.expiry)), disc(std::exp(-m.rate * m.expiry)) {}
};

// Calls sink(y, x, n) for samples [first, last) in order, at most kBatch at a
// time: y = discounted payoff and x = discounted terminal spot of each sample.
// A sample is one path, or with `antithetic` the pair (z_k, -z_k), whose y and x
// are the means over the pair. Plain samples are exactly the values of
// PhiloxRng(seed, k).normal() fed through gbm_step.
template <Payoff P, class Sink>
void for_each_gbm_sample(const GbmTerms& t, const P& payoff, std::uint64_t seed,
                         bool antithetic, std::uint64_t first, std::uint64_t last, Sink&& sink) {
  double z[kBatch];
  double up[kBatch];
  double down[kBatch];
  double y[kBatch];
  double x[kBatch];
  for (std::uint64_t i = first; i < last;) {
    const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    gbm_normals(seed, i, z);
    if (!antithetic) {
      for (std::size_t j = 0; j < kBatch; ++j) up[j] = gbm_step(t.spot, t.drift, t.diffusion, z[j]);
      for (std::size_t j = 0; j < n; ++j) {
        y[j] = t.disc * payoff(up[j]);
        x[j] = t.disc * up[j];
      }
    } else {
      for (std::size_t j = 0; j < kBatch; ++j) {
        up[j] = gbm_step(t.spot, t.drift, t.diffusion, z[j]);
        down[j] = gbm_step(t.spot, t.drift, t.diffusion, -z[j]);
      }
      for (std::size_t j = 0; j < n; ++j) {
        y[j] = 0.5 * (t.disc * payoff(up[j]) + t.disc * payoff(down[j]));
        x[j] = 0.5 * (t.disc * up[j] + t.disc * down[j]);
      }
    }
    sink(static_cast<const double*>(y), static_cast<const double*>(x), n);
    i += n;
  }
}

// Discounted payoff moments over plain paths [first, last), with LaneMoments.
template <Payoff P>
[[nodiscard]] Moments gbm_moments(const bs::Params& m, const P& payoff, std::uint64_t seed,
                                  std::uint64_t first, std::uint64_t last) {
  LaneMoments acc;
  for_each_gbm_sample(GbmTerms(m), payoff, seed, false, first, last,
                      [&](const double* y, const double*, std::size_t n) { acc.add(y, n); });
  return acc.total();
}

// Sequential reference: adds the discounted payoffs of paths [first, last) to
// `acc` one by one, in path order. Same path values as gbm_moments; slower.
template <Payoff P>
void accumulate_gbm(const bs::Params& m, const P& payoff, std::uint64_t seed,
                    std::uint64_t first, std::uint64_t last, Moments& acc) {
  for_each_gbm_sample(GbmTerms(m), payoff, seed, false, first, last,
                      [&](const double* y, const double*, std::size_t n) {
                        for (std::size_t j = 0; j < n; ++j) acc.add(y[j]);
                      });
}

// pool == nullptr runs on the calling thread; the result bits are the same.
// Samples are chunked like paths (mcr/parallel.hpp), so every option is
// bit-identical for any thread count. Throws std::invalid_argument for an odd
// n_paths with antithetic sampling.
template <Payoff P>
[[nodiscard]] McResult price_gbm(const bs::Params& m, const P& payoff, std::uint64_t n_paths,
                                 std::uint64_t seed, ThreadPool* pool = nullptr,
                                 McOptions opt = {}) {
  if (opt.antithetic && n_paths % 2 != 0)
    throw std::invalid_argument("price_gbm: antithetic sampling needs an even path count");
  const std::uint64_t samples = opt.antithetic ? n_paths / 2 : n_paths;
  const GbmTerms t(m);

  if (!opt.control_variate) {
    const Moments acc = reduce_chunks<Moments>(
        pool, samples,
        [&](PathRange r) {
          LaneMoments lanes;
          for_each_gbm_sample(t, payoff, seed, opt.antithetic, r.first, r.last,
                              [&](const double* y, const double*, std::size_t n) { lanes.add(y, n); });
          return lanes.total();
        },
        [](Moments& total, const Moments& part) { total.merge(part); });
    return {acc.mean(), acc.std_error(), n_paths, samples};
  }

  const CoMoments acc = reduce_chunks<CoMoments>(
      pool, samples,
      [&](PathRange r) {
        LaneCoMoments lanes;
        for_each_gbm_sample(t, payoff, seed, opt.antithetic, r.first, r.last,
                            [&](const double* y, const double* x, std::size_t n) {
                              lanes.add(x, y, n);
                            });
        return lanes.total();
      },
      [](CoMoments& total, const CoMoments& part) { total.merge(part); });
  const double b = acc.sxx() > 0.0 ? acc.sxy() / acc.sxx() : 0.0;
  const double price = acc.mean_y() - b * (acc.mean_x() - m.spot);
  const double resid_ss = std::max(0.0, acc.syy() - b * acc.sxy());
  const double nd = static_cast<double>(acc.count());
  const double se = acc.count() > 2 ? std::sqrt(resid_ss / (nd - 2.0) / nd) : 0.0;
  return {price, se, n_paths, samples, b};
}

}  // namespace mcr
