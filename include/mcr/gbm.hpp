#pragma once
// Single-asset GBM Monte Carlo pricer for European payoffs.
// Path i draws from Philox stream i, and the reduction over paths is chunked in a
// fixed order (mcr/parallel.hpp), so the result depends only on (seed, n_paths):
// it is bit-identical with or without a thread pool, for any pool size.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>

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
  std::uint64_t paths;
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
[[nodiscard]] inline double gbm_step(double spot, double drift_term, double vol_term,
                                     double z) noexcept {
  return spot * math::exp(math::muladd(vol_term, z, drift_term));
}

// Paths are simulated in batches of kBatch, one stage at a time over the whole
// batch (structure of arrays): random blocks, then Box-Muller, then exp, then
// payoffs. Each stage's iterations are independent, so the CPU overlaps paths
// instead of waiting on one path's dependency chain. A path's value is the same
// as PhiloxRng(seed, path).normal() fed through gbm_step.
inline constexpr std::size_t kBatch = 64;

// Terminal spots of the kBatch paths [first, first + kBatch) into out[0, kBatch).
// Always the whole batch: fixed trip counts vectorise, and callers that need
// fewer paths ignore the rest.
inline void gbm_terminal_spots(double spot, double drift_term, double vol_term,
                               std::uint64_t seed, std::uint64_t first, double* out) noexcept {
  std::uint64_t lo[kBatch];
  std::uint64_t hi[kBatch];
  philox_blocks<kBatch>(seed, first, 0, lo, hi);
  for (std::size_t j = 0; j < kBatch; ++j)
    out[j] = box_muller_radius(to_unit_open0(lo[j])) * box_muller_angle(to_unit(hi[j])).cos;
  for (std::size_t j = 0; j < kBatch; ++j) out[j] = gbm_step(spot, drift_term, vol_term, out[j]);
}

// Calls sink(values, n) with the discounted payoffs of paths [first, last), in
// path order, at most kBatch at a time.
template <Payoff P, class Sink>
void for_each_gbm_payoff(const bs::Params& m, const P& payoff, std::uint64_t seed,
                         std::uint64_t first, std::uint64_t last, Sink&& sink) {
  const double drift = gbm_drift_term(m.rate, m.vol, m.expiry);
  const double diffusion = gbm_vol_term(m.vol, m.expiry);
  const double disc = std::exp(-m.rate * m.expiry);
  double v[kBatch];
  for (std::uint64_t i = first; i < last;) {
    const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(kBatch, last - i));
    gbm_terminal_spots(m.spot, drift, diffusion, seed, i, v);
    for (std::size_t j = 0; j < n; ++j) v[j] = disc * payoff(v[j]);
    sink(static_cast<const double*>(v), n);
    i += n;
  }
}

// Discounted payoff moments over paths [first, last), with LaneMoments.
template <Payoff P>
[[nodiscard]] Moments gbm_moments(const bs::Params& m, const P& payoff, std::uint64_t seed,
                                  std::uint64_t first, std::uint64_t last) {
  LaneMoments acc;
  for_each_gbm_payoff(m, payoff, seed, first, last,
                      [&](const double* v, std::size_t n) { acc.add(v, n); });
  return acc.total();
}

// Sequential reference: adds the discounted payoffs of paths [first, last) to
// `acc` one by one, in path order. Same path values as gbm_moments; slower.
template <Payoff P>
void accumulate_gbm(const bs::Params& m, const P& payoff, std::uint64_t seed,
                    std::uint64_t first, std::uint64_t last, Moments& acc) {
  for_each_gbm_payoff(m, payoff, seed, first, last, [&](const double* v, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) acc.add(v[j]);
  });
}

// pool == nullptr runs on the calling thread; the result bits are the same.
template <Payoff P>
[[nodiscard]] McResult price_gbm(const bs::Params& m, const P& payoff, std::uint64_t n_paths,
                                 std::uint64_t seed, ThreadPool* pool = nullptr) {
  const Moments acc = reduce_chunks<Moments>(
      pool, n_paths, [&](PathRange r) { return gbm_moments(m, payoff, seed, r.first, r.last); },
      [](Moments& total, const Moments& part) { total.merge(part); });
  return {acc.mean(), acc.std_error(), acc.count()};
}

}  // namespace mcr
