#pragma once
// Single-asset GBM Monte Carlo pricer for European payoffs.
// Path i draws from Philox stream i, so the result depends only on (seed, n_paths),
// never on evaluation order. That property is what the multithreaded runner
// will rely on.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>

#include "mcr/black_scholes.hpp"
#include "mcr/moments.hpp"
#include "mcr/philox.hpp"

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
// same floating-point expressions (including any FMA contraction the compiler
// applies) and a one-asset path is bit-identical across engines.
[[nodiscard]] inline double gbm_drift_term(double mu, double vol, double t) noexcept {
  return (mu - 0.5 * vol * vol) * t;
}
[[nodiscard]] inline double gbm_vol_term(double vol, double t) noexcept {
  return vol * std::sqrt(t);
}
[[nodiscard]] inline double gbm_step(double spot, double drift_term, double vol_term,
                                     double z) noexcept {
  return spot * std::exp(drift_term + vol_term * z);
}

// Accumulate discounted payoffs for paths [first, last) into `acc`.
template <Payoff P>
void accumulate_gbm(const bs::Params& m, const P& payoff, std::uint64_t seed,
                    std::uint64_t first, std::uint64_t last, Moments& acc) {
  const double drift = gbm_drift_term(m.rate, m.vol, m.expiry);
  const double diffusion = gbm_vol_term(m.vol, m.expiry);
  const double disc = std::exp(-m.rate * m.expiry);
  for (std::uint64_t i = first; i < last; ++i) {
    PhiloxRng rng(seed, i);
    const double st = gbm_step(m.spot, drift, diffusion, rng.normal());
    acc.add(disc * payoff(st));
  }
}

template <Payoff P>
[[nodiscard]] McResult price_gbm(const bs::Params& m, const P& payoff, std::uint64_t n_paths,
                                 std::uint64_t seed) {
  Moments acc;
  accumulate_gbm(m, payoff, seed, 0, n_paths, acc);
  return {acc.mean(), acc.std_error(), acc.count()};
}

}  // namespace mcr
