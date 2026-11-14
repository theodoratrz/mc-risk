#pragma once
// Monte Carlo VaR and CVaR (expected shortfall) from simulated portfolio P&L.
//
// Conventions: losses are L = -P&L and both measures are reported as positive
// losses. With n samples and confidence alpha, the tail holds the
// m = ceil(n (1 - alpha)) largest losses; VaR is the smallest loss in the tail
// (the m-th largest loss) and CVaR is the mean loss over the tail.
//
// Determinism: tail_risk depends only on the multiset of P&L values, not on
// their order, so it is bit-identical however the buffer was produced or
// reordered. simulate_risk computes the P&L moments in path order before any
// reordering.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "mcr/moments.hpp"
#include "mcr/multi_gbm.hpp"

namespace mcr {

// m = ceil(n (1 - alpha)), clamped to [1, n].
//
// The naive double expression is off by one for the most common inputs:
// 1e6 * (1 - 0.99) evaluates to 10000.00000000001 and ceil gives 10001. The
// error comes from alpha not being representable (|delta alpha| <= eps/2, times
// n) plus the product's rounding (<= x eps/2 <= n eps/2), so it is at most n*eps.
// A value within 4 n eps of an integer is therefore taken to be that integer.
// That misreads a genuinely fractional n (1 - alpha) only if its distance to an
// integer is below 4 n eps; for alpha with d decimal digits the distance is at
// least 10^-d, so this is exact for n < 10^-d / (4 eps), e.g. n < 1.1e11 at d = 4.
[[nodiscard]] inline std::uint64_t tail_size(std::uint64_t n, double confidence) {
  if (n == 0) throw std::invalid_argument("tail_size: no samples");
  if (!(confidence > 0.0 && confidence < 1.0))
    throw std::invalid_argument("tail_size: confidence must be in (0, 1)");
  const double nd = static_cast<double>(n);
  const double x = nd * (1.0 - confidence);
  const double nearest = std::round(x);
  const double tol = 4.0 * std::numeric_limits<double>::epsilon() * nd;
  const double m = std::abs(x - nearest) <= tol ? nearest : std::ceil(x);
  return std::clamp<std::uint64_t>(static_cast<std::uint64_t>(m), 1, n);
}

struct TailRisk {
  double confidence;
  std::uint64_t tail_size;
  double var;   // positive = loss
  double cvar;  // positive = loss
};

// Reorders `pnl` (keeping every value): afterwards pnl[0, tail_size) holds the
// tail sorted from worst to best. `pnl` must not contain NaN.
[[nodiscard]] inline TailRisk tail_risk(std::span<double> pnl, double confidence) {
  const std::uint64_t m = tail_size(pnl.size(), confidence);
  const auto tail_end = pnl.begin() + static_cast<std::ptrdiff_t>(m);
  // The m smallest P&L values are the m largest losses.
  std::nth_element(pnl.begin(), tail_end - 1, pnl.end());
  // Sorting fixes the summation order, so CVaR does not depend on how
  // nth_element happened to arrange the tail.
  std::sort(pnl.begin(), tail_end - 1);
  double sum = 0.0;
  for (auto it = pnl.begin(); it != tail_end; ++it) sum += *it;
  return {confidence, m, -*(tail_end - 1), -sum / static_cast<double>(m)};
}

struct RiskReport {
  Moments pnl;                  // accumulated in path order
  std::vector<TailRisk> tails;  // one per requested confidence, in request order
};

// Simulates n_paths of portfolio P&L and measures them. Holds all P&L samples
// in memory (8 bytes per path) because the quantile needs them.
[[nodiscard]] inline RiskReport simulate_risk(const CorrelatedGbm& model, const Portfolio& pf,
                                              std::uint64_t n_paths, std::uint64_t seed,
                                              std::span<const double> confidences) {
  std::vector<double> pnl(n_paths);
  simulate_pnl(model, pf, seed, 0, n_paths, pnl);
  RiskReport report;
  for (double v : pnl) report.pnl.add(v);
  report.tails.reserve(confidences.size());
  for (double c : confidences) report.tails.push_back(tail_risk(pnl, c));
  return report;
}

}  // namespace mcr
