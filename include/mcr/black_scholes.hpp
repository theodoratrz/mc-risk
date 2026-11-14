#pragma once
// Closed-form Black-Scholes prices for European options. Used as ground truth
// to validate the Monte Carlo engine.

#include <cmath>
#include <numbers>

namespace mcr::bs {

[[nodiscard]] inline double norm_cdf(double x) noexcept {
  return 0.5 * std::erfc(-x * std::numbers::sqrt2 / 2.0);
}

struct Params {
  double spot;
  double strike;
  double rate;   // continuously compounded risk-free rate
  double vol;    // annualised volatility
  double expiry; // years
};

[[nodiscard]] inline double call(const Params& p) noexcept {
  const double sd = p.vol * std::sqrt(p.expiry);
  const double d1 =
      (std::log(p.spot / p.strike) + (p.rate + 0.5 * p.vol * p.vol) * p.expiry) / sd;
  const double d2 = d1 - sd;
  return p.spot * norm_cdf(d1) - p.strike * std::exp(-p.rate * p.expiry) * norm_cdf(d2);
}

[[nodiscard]] inline double put(const Params& p) noexcept {
  // Put-call parity: C - P = S - K e^{-rT}
  return call(p) - p.spot + p.strike * std::exp(-p.rate * p.expiry);
}

}  // namespace mcr::bs
