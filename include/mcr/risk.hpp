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
// reordered. simulate_risk computes the P&L moments with the fixed chunked
// reduction of mcr/parallel.hpp before any reordering, so the whole report is
// bit-identical for any thread count.
//
// With importance sampling every value x_i carries a likelihood-ratio weight
// W_i, and the loss distribution is estimated by the weighted empirical CDF
//   F(x) = (1/n) sum_i W_i 1{x_i <= x}.
// VaR is -x at the first value, in increasing order, where F reaches 1 - alpha;
// CVaR is the mean loss over exactly 1 - alpha of probability mass, taking only
// the part of the last value's weight that is needed. With all weights 1 this is
// the same VaR as tail_risk and, when n (1 - alpha) is an integer, the same CVaR
// up to rounding.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "mcr/moments.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/normal.hpp"
#include "mcr/parallel.hpp"
#include "mcr/thread_pool.hpp"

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

namespace detail {

// VaR and CVaR from the m smallest values of `v`, which must hold at least m
// values and include the m smallest P&L values of the whole sample. Reorders
// `v`: afterwards v[0, m) is the tail sorted from worst to best.
[[nodiscard]] inline TailRisk tail_from(std::span<double> v, std::uint64_t m, double confidence) {
  const auto tail_end = v.begin() + static_cast<std::ptrdiff_t>(m);
  // The m smallest P&L values are the m largest losses.
  std::nth_element(v.begin(), tail_end - 1, v.end());
  // Sorting fixes the summation order, so CVaR does not depend on how
  // nth_element happened to arrange the tail.
  std::sort(v.begin(), tail_end - 1);
  double sum = 0.0;
  for (auto it = v.begin(); it != tail_end; ++it) sum += *it;
  return {confidence, m, -*(tail_end - 1), -sum / static_cast<double>(m)};
}

}  // namespace detail

// Reorders `pnl` (keeping every value): afterwards pnl[0, tail_size) holds the
// tail sorted from worst to best. `pnl` must not contain NaN.
[[nodiscard]] inline TailRisk tail_risk(std::span<double> pnl, double confidence) {
  return detail::tail_from(pnl, tail_size(pnl.size(), confidence), confidence);
}

namespace detail {

// The fixed sample that both tail estimators read their pivot or bracket from:
// kSampleBlocks blocks of kBatch consecutive values, block b starting at
// sample_start(b, n), spread evenly over the n values. Consecutive values let a
// run that does not keep its P&L simulate the sample with the batch kernels
// before the main pass. Starts are even, so antithetic pairs stay whole; for
// n >= kMinSampled the blocks do not overlap.
inline constexpr std::uint64_t kSampleBlocks = 1024;
inline constexpr std::uint64_t kMinSampled = kSampleBlocks * kBatch;  // 65536 = 4 chunks

[[nodiscard]] constexpr std::uint64_t sample_start(std::uint64_t b, std::uint64_t n) noexcept {
  return (b * (n / kSampleBlocks)) & ~std::uint64_t{1};
}

// Pivot for keeping the m_max smallest of n values: in the sample, the order
// statistic at 1.25x the deepest tail fraction plus 64. Its sampling error is a
// few percent of that, so falling short of m_max candidates essentially never
// happens. Reorders `sample`.
[[nodiscard]] inline double tail_pivot(std::vector<double>& sample, std::uint64_t n,
                                       std::uint64_t m_max) {
  const double frac = static_cast<double>(m_max) / static_cast<double>(n);
  const auto pos = std::min<std::size_t>(
      sample.size() - 1,
      static_cast<std::size_t>(1.25 * frac * static_cast<double>(sample.size())) + 64);
  std::nth_element(sample.begin(), sample.begin() + static_cast<std::ptrdiff_t>(pos), sample.end());
  return sample[pos];
}

}  // namespace detail

// VaR and CVaR at each confidence (results in request order) without touching
// `pnl`, bit-identical to tail_risk on a copy. `pnl` must not contain NaN.
//
// Rather than select over all n values, it keeps only candidates: values at or
// below a pivot taken from a fixed sample (detail::sample_start), slightly past
// the deepest quantile requested. The candidates include the m smallest values whenever there are at
// least m of them, and the m smallest values are the same multiset either way,
// so the result is exact; if the pivot falls short, it selects over everything.
// Counting and copying candidates run on `pool` if given, chunk by chunk into
// fixed slots. At 99% this selects over ~1.4% of the values.
[[nodiscard]] inline std::vector<TailRisk> tail_risks(std::span<const double> pnl,
                                                      std::span<const double> confidences,
                                                      ThreadPool* pool = nullptr) {
  const std::uint64_t n = pnl.size();
  std::vector<std::uint64_t> sizes;
  sizes.reserve(confidences.size());
  std::uint64_t m_max = 0;
  for (double c : confidences) {
    sizes.push_back(tail_size(n, c));
    m_max = std::max(m_max, sizes.back());
  }
  std::vector<TailRisk> out;
  out.reserve(confidences.size());
  auto measure = [&](std::span<double> candidates) {
    for (std::size_t i = 0; i < confidences.size(); ++i)
      out.push_back(detail::tail_from(candidates, sizes[i], confidences[i]));
  };

  // Small samples, or a tail that is most of the sample: select over a copy.
  if (confidences.empty() || n < detail::kMinSampled || m_max > n / 4) {
    std::vector<double> copy(pnl.begin(), pnl.end());
    measure(copy);
    return out;
  }

  std::vector<double> sample;
  sample.reserve(static_cast<std::size_t>(detail::kMinSampled));
  for (std::uint64_t b = 0; b < detail::kSampleBlocks; ++b) {
    const std::uint64_t first = detail::sample_start(b, n);
    sample.insert(sample.end(), pnl.begin() + static_cast<std::ptrdiff_t>(first),
                  pnl.begin() + static_cast<std::ptrdiff_t>(first + kBatch));
  }
  const double pivot = detail::tail_pivot(sample, n, m_max);

  // Count candidates per chunk, then copy them into slots at prefix-sum offsets.
  const auto chunks = static_cast<std::size_t>(chunk_count(n));
  std::vector<std::uint64_t> offset(chunks + 1, 0);
  for_each_chunk(pool, n, [&](std::uint64_t c, PathRange r) {
    std::uint64_t k = 0;
    for (std::uint64_t i = r.first; i < r.last; ++i) k += pnl[i] <= pivot;
    offset[static_cast<std::size_t>(c) + 1] = k;
  });
  for (std::size_t c = 0; c < chunks; ++c) offset[c + 1] += offset[c];
  if (offset[chunks] < m_max) {
    std::vector<double> copy(pnl.begin(), pnl.end());
    measure(copy);
    return out;
  }
  std::vector<double> candidates(static_cast<std::size_t>(offset[chunks]));
  for_each_chunk(pool, n, [&](std::uint64_t c, PathRange r) {
    auto dst = candidates.begin() + static_cast<std::ptrdiff_t>(offset[static_cast<std::size_t>(c)]);
    for (std::uint64_t i = r.first; i < r.last; ++i)
      if (pnl[i] <= pivot) *dst++ = pnl[i];
  });
  measure(candidates);
  return out;
}

namespace detail {

struct WeightedValue {
  double x;
  double w;
  friend bool operator<(const WeightedValue& a, const WeightedValue& b) noexcept {
    return a.x < b.x || (a.x == b.x && a.w < b.w);
  }
};

// The weight, weighted sum and count of the values below a bracket [lo, hi],
// and the values inside it. Chunks are merged in order, so the sums are fixed
// by the data alone.
struct WeightedSplit {
  double below_w = 0.0;
  double below_wx = 0.0;
  std::uint64_t below_count = 0;
  std::vector<WeightedValue> inside;
};

// Adds values x[i] (weights w[i]) to `s` in order: below lo to the sums, inside
// [lo, hi] to the values.
inline void split_into(WeightedSplit& s, const double* x, const double* w, std::size_t count,
                       double lo, double hi) {
  for (std::size_t i = 0; i < count; ++i) {
    if (x[i] < lo) {
      s.below_w += w[i];
      s.below_wx = math::muladd(w[i], x[i], s.below_wx);
      ++s.below_count;
    } else if (x[i] <= hi) {
      s.inside.push_back({x[i], w[i]});
    }
  }
}

inline void merge_split(WeightedSplit& total, const WeightedSplit& part) {
  total.below_w += part.below_w;
  total.below_wx += part.below_wx;
  total.below_count += part.below_count;
  total.inside.insert(total.inside.end(), part.inside.begin(), part.inside.end());
}

[[nodiscard]] inline WeightedSplit split_weighted(std::span<const double> x,
                                                  std::span<const double> w, double lo, double hi,
                                                  ThreadPool* pool) {
  return reduce_chunks<WeightedSplit>(
      pool, x.size(),
      [&](PathRange r) {
        WeightedSplit s;
        split_into(s, x.data() + r.first, w.data() + r.first,
                   static_cast<std::size_t>(r.last - r.first), lo, hi);
        return s;
      },
      merge_split);
}

// Walks the sorted values inside the bracket from the mass below it until the
// weight reaches `target` (n (1 - alpha), with the same 4 n eps slack as
// tail_size so unit weights land on the same value). Returns false if the
// boundary is not inside the bracket. With `whole` (the bracket is everything),
// running out of values puts the rest of the mass on the largest one.
[[nodiscard]] inline bool walk_weighted(const WeightedSplit& s, double target, double slack,
                                        bool whole, double confidence, TailRisk& out) {
  if (s.below_w >= target - slack && s.below_count > 0) return false;
  double cum = s.below_w;
  double wx = s.below_wx;
  std::uint64_t count = s.below_count;
  for (std::size_t i = 0; i < s.inside.size(); ++i) {
    const WeightedValue& v = s.inside[i];
    ++count;
    if (cum + v.w >= target - slack || (whole && i + 1 == s.inside.size())) {
      wx = math::muladd(target - cum, v.x, wx);
      out = {confidence, count, -v.x, -wx / target};
      return true;
    }
    cum += v.w;
    wx = math::muladd(v.w, v.x, wx);
  }
  return false;
}

struct Bracket {
  double lo;
  double hi;
};

// For each confidence, the bracket of P&L values around VaR read off the fixed
// sample of (value, weight) pairs: where the sample's own weighted F is within
// 10% of 1 - alpha, widened by 64 sample values each way (infinite where that
// runs off the sample). The sample's error there measured about 1%, so VaR is
// almost always inside. Reorders `sample`.
[[nodiscard]] inline std::vector<Bracket> weighted_brackets(std::vector<WeightedValue>& sample,
                                                            std::uint64_t n,
                                                            std::span<const double> confidences) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  std::sort(sample.begin(), sample.end());
  std::vector<double> cum(sample.size());
  double acc = 0.0;
  for (std::size_t i = 0; i < sample.size(); ++i) cum[i] = acc += sample[i].w;
  const double nd = static_cast<double>(n);
  const double per_value = static_cast<double>(sample.size()) / nd;  // sample F = cum / sample size
  std::vector<Bracket> out;
  for (double c : confidences) {
    const double target = nd * (1.0 - c);
    // First sample index whose F reaches `fraction` of the target.
    auto index_at = [&](double fraction) {
      const double want = fraction * target * per_value;
      return static_cast<std::size_t>(std::lower_bound(cum.begin(), cum.end(), want) - cum.begin());
    };
    const std::size_t lo_i = index_at(0.9);
    const std::size_t hi_i = index_at(1.1);
    out.push_back({lo_i < 64 ? -kInf : sample[lo_i - 64].x,
                   hi_i + 64 >= sample.size() ? kInf : sample[hi_i + 64].x});
  }
  return out;
}

// The weighted VaR/CVaR from a split over `bracket` into `out`; false if VaR is
// not inside the bracket. Sorts the split's values.
[[nodiscard]] inline bool weighted_tail_from(WeightedSplit& s, Bracket bracket, std::uint64_t n,
                                             double confidence, TailRisk& out) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const double nd = static_cast<double>(n);
  const double slack = 4.0 * std::numeric_limits<double>::epsilon() * nd;
  std::sort(s.inside.begin(), s.inside.end());
  const bool whole = bracket.lo == -kInf && bracket.hi == kInf;
  return walk_weighted(s, nd * (1.0 - confidence), slack, whole, confidence, out);
}

}  // namespace detail

// VaR and CVaR at each confidence (in request order) of the weighted sample
// (pnl[i], weight[i]), as defined at the top of this file; tail_size is the
// number of values at or beyond VaR. Neither span is modified, and the result
// is the same for any pool. Throws std::invalid_argument on empty or mismatched
// spans or a confidence outside (0, 1). Values and weights must not be NaN, and
// weights must be non-negative.
//
// It never sorts the whole sample. For each confidence a bracket around VaR is
// read off a fixed sample (detail::weighted_brackets); one parallel pass
// sums the weight below the bracket and collects the values inside, and only
// those are sorted. If VaR turns out not to be inside, it uses the whole sample.
// Under a shift that centres the paths on VaR, half the values are in the tail,
// so a selection like tail_risks' would save nothing.
[[nodiscard]] inline std::vector<TailRisk> weighted_tail_risks(std::span<const double> pnl,
                                                               std::span<const double> weight,
                                                               std::span<const double> confidences,
                                                               ThreadPool* pool = nullptr) {
  const std::uint64_t n = pnl.size();
  if (n == 0) throw std::invalid_argument("weighted_tail_risks: no samples");
  if (weight.size() != pnl.size())
    throw std::invalid_argument("weighted_tail_risks: weight size does not match P&L size");
  for (double c : confidences)
    if (!(c > 0.0 && c < 1.0))
      throw std::invalid_argument("weighted_tail_risks: confidence must be in (0, 1)");
  constexpr double kInf = std::numeric_limits<double>::infinity();
  auto whole = [&](double c) {
    detail::WeightedSplit s = detail::split_weighted(pnl, weight, -kInf, kInf, pool);
    TailRisk t{};
    (void)detail::weighted_tail_from(s, {-kInf, kInf}, n, c, t);
    return t;
  };

  std::vector<TailRisk> out;
  out.reserve(confidences.size());
  if (n < detail::kMinSampled) {
    for (double c : confidences) out.push_back(whole(c));
    return out;
  }
  std::vector<detail::WeightedValue> sample;
  sample.reserve(static_cast<std::size_t>(detail::kMinSampled));
  for (std::uint64_t b = 0; b < detail::kSampleBlocks; ++b)
    for (std::uint64_t i = detail::sample_start(b, n), e = i + kBatch; i < e; ++i)
      sample.push_back({pnl[i], weight[i]});
  const auto brackets = detail::weighted_brackets(sample, n, confidences);
  for (std::size_t k = 0; k < confidences.size(); ++k) {
    detail::WeightedSplit s =
        detail::split_weighted(pnl, weight, brackets[k].lo, brackets[k].hi, pool);
    TailRisk t{};
    out.push_back(detail::weighted_tail_from(s, brackets[k], n, confidences[k], t)
                      ? t
                      : whole(confidences[k]));
  }
  return out;
}

// Paths per pilot stage of fit_shift_mixture.
inline constexpr std::uint64_t kPilotPaths = std::uint64_t{1} << 14;

// The importance-sampling mixture for VaR at `confidence`, fitted by pilot
// stages of kPilotPaths paths each, on seeds derived from `seed` (the main
// run's paths are not reused):
//  1. the single gradient shift (loss_shift at Phi^-1(confidence)) gives the
//     loss level, an estimate of VaR;
//  2. the loss region's design points at that level give the components
//     (loss_shift_mixture), which find the directions losses come from, plus
//     the defensive unshifted component;
//  3. fit.cross_entropy_steps updates move each shifted component to the
//     weighted mean of the pilot's tail paths it is responsible for (radially,
//     along its own direction, by default), and share 1 - defensive between
//     them by their part of the tail, with a floor of 0.1%. A design point
//     sits on the region's edge; for a curved region the tail's mean is a
//     better centre.
// The means are taken over the shifted correlated normals w' = L z' and mapped
// back with L^-1, so the pilot runs the batched kernel. Deterministic in seed.
[[nodiscard]] inline ShiftMixture fit_shift_mixture(const CorrelatedGbm& model,
                                                    const Portfolio& pf, double confidence,
                                                    std::uint64_t seed, ThreadPool* pool = nullptr,
                                                    const MixtureFit& fit = {}) {
  if (!(confidence > 0.0 && confidence < 1.0))
    throw std::invalid_argument("fit_shift_mixture: confidence must be in (0, 1)");
  constexpr std::uint64_t kStageSeed = 0x9E3779B97F4A7C15ULL;
  const auto np = static_cast<std::size_t>(kPilotPaths);
  const std::size_t na = model.size();
  const double sd = norm_inv(confidence);
  const double conf[] = {confidence};
  std::vector<double> x(np), wt(np);

  const MeanShift single = loss_shift(model, pf, sd);
  simulate_pnl_shifted(model, pf, single, seed ^ kStageSeed, 0, np, x, wt, pool);
  const double level = weighted_tail_risks(x, wt, conf, pool)[0].var;
  ShiftMixture mix = loss_shift_mixture(model, pf, level, sd, fit);
  const std::size_t first_shifted = fit.defensive > 0.0 ? 1 : 0;

  const Matrix& l = model.cholesky_factor();
  // v <- L^-1 v (forward substitution) and v <- L^-T v (back substitution).
  auto solve_l = [&](std::vector<double>& v) {
    for (std::size_t k = 0; k < na; ++k) {
      for (std::size_t j = 0; j < k; ++j) v[k] -= l(k, j) * v[j];
      v[k] /= l(k, k);
    }
  };
  auto solve_lt = [&](std::vector<double>& v) {
    for (std::size_t k = na; k-- > 0;) {
      for (std::size_t j = k + 1; j < na; ++j) v[k] -= l(j, k) * v[j];
      v[k] /= l(k, k);
    }
  };
  const detail::PnlTerms terms(model, pf);
  for (int stage = 1; stage <= fit.cross_entropy_steps; ++stage) {
    const std::size_t nk = mix.size();
    std::vector<double> wp(np * na), resp(np * nk);
    std::vector<double> w(na * kBatch), prices(na * kBatch), a(nk * kBatch);
    for (std::size_t i = 0; i < np; i += kBatch) {
      const std::size_t m = std::min<std::size_t>(kBatch, np - i);
      detail::mixture_batch(model, terms, mix,
                            seed ^ (kStageSeed + static_cast<std::uint64_t>(stage)), i, m, w,
                            prices, a, &x[i], &wt[i], &wp[i * na], &resp[i * nk]);
    }
    const double var = weighted_tail_risks(x, wt, conf, pool)[0].var;
    // Per component: its direction d (unit, in z) and, as e = L^-T d, the
    // projection z' . d = e . w'.
    std::vector<std::vector<double>> dir(nk), proj(nk);
    for (std::size_t c = first_shifted; c < nk; ++c) {
      std::vector<double> theta = mix.components()[c].shift;  // L theta
      solve_l(theta);
      const double norm = std::sqrt(detail::norm_sq(theta));
      if (!(norm > 0.0)) continue;
      for (double& v : theta) v /= norm;
      dir[c] = theta;
      solve_lt(theta);
      proj[c] = std::move(theta);
    }
    std::vector<double> mass(nk, 0.0), radius(nk, 0.0), mean(nk * na, 0.0);
    for (std::size_t i = 0; i < np; ++i) {
      if (!(x[i] <= -var)) continue;
      for (std::size_t c = first_shifted; c < nk; ++c) {
        const double f = wt[i] * resp[i * nk + c];
        mass[c] += f;
        if (fit.radial) {
          if (proj[c].empty()) continue;
          double t = 0.0;
          for (std::size_t k = 0; k < na; ++k) t += proj[c][k] * wp[i * na + k];
          radius[c] += f * t;
        } else {
          for (std::size_t k = 0; k < na; ++k) mean[c * na + k] += f * wp[i * na + k];
        }
      }
    }
    double total = 0.0;
    for (std::size_t c = first_shifted; c < nk; ++c) total += mass[c];
    if (!(total > 0.0)) break;
    std::vector<MeanShift> comps;
    std::vector<double> probs;
    if (first_shifted == 1) {
      comps.push_back(mix.components()[0]);
      probs.push_back(fit.defensive);
    }
    for (std::size_t c = first_shifted; c < nk; ++c) {
      std::vector<double> theta;
      if (mass[c] > 0.0 && fit.radial && !dir[c].empty() && radius[c] > 0.0) {
        theta = dir[c];
        for (double& v : theta) v *= radius[c] / mass[c];
      } else if (mass[c] > 0.0 && !fit.radial) {
        theta.assign(mean.begin() + static_cast<std::ptrdiff_t>(c * na),
                     mean.begin() + static_cast<std::ptrdiff_t>((c + 1) * na));
        for (double& v : theta) v /= mass[c];
        solve_l(theta);
      }
      if (theta.empty())
        comps.push_back(mix.components()[c]);
      else
        comps.emplace_back(model, theta);
      probs.push_back((1.0 - fit.defensive) * std::max(mass[c] / total, 1e-3));
    }
    mix = ShiftMixture(std::move(comps), std::move(probs));
  }
  return mix;
}

struct RiskReport {
  Moments pnl;                  // P&L distribution: per-chunk in path order, chunks merged in
                                // order; empty with importance sampling
  double mean_std_error = 0.0;  // standard error of pnl.mean(); with antithetic pairs,
                                // computed from the pair means (paired values are not
                                // independent); NaN with importance sampling
  std::vector<TailRisk> tails;  // one per requested confidence, in request order
  std::size_t shift_components = 0;  // importance sampling: shifts in the mixture (1 = single)
  std::uint64_t tail_values_kept = 0;  // P&L values held for VaR and CVaR: n_paths when the
                                       // run keeps every value, far fewer when bounded
};

// How simulate_risk holds the P&L values it reads VaR and CVaR from. Both modes
// give the same bits.
//   full:      keeps every value (8 bytes per value, 16 with importance sampling).
//   bounded:   simulates a fixed sample first (detail::sample_start), then keeps
//              only the values that can matter: those at or below a pivot past
//              the deepest VaR, or with importance sampling those inside each
//              confidence's bracket around VaR. Memory follows the tail, not
//              n_paths; the sample costs kMinSampled extra paths. Applies when
//              n_paths >= kMinSampled and the deepest tail is at most a quarter
//              of the values (or with importance sampling, always), else full.
//   automatic: bounded from kBoundedTailFrom values on, where the sample costs
//              under 2% and the full buffer would be 32 MB or more.
enum class TailMemory { automatic, bounded, full };
inline constexpr std::uint64_t kBoundedTailFrom = std::uint64_t{1} << 22;

struct RiskOptions {
  // Pairs each path's normals z with -z (simulate_pnl_antithetic): n_paths
  // counts P&L values and must be even. The partner reuses the random numbers
  // and correlation product, so it is cheaper per value. It sharply reduces the
  // error of the P&L mean for near-linear portfolios, but not that of VaR or
  // CVaR: when z lands in the loss tail, -z almost never does, so tail values
  // are close to independent.
  bool antithetic = false;

  // Mean-shift importance sampling toward losses (loss_shift): each path is
  // drawn around the loss region and weighted by its likelihood ratio, and VaR
  // and CVaR come from weighted_tail_risks. Far more paths land in the tail, so
  // deep quantiles need far fewer paths. The shift is `importance_shift`
  // standard deviations, or by default Phi^-1 of the highest confidence
  // requested, which centres the paths on that VaR. The report's P&L moments
  // are left empty (count 0, mean_std_error NaN): weighted estimates of them
  // are hundreds of times noisier than a plain run's, since the paths that
  // matter for the mean are the ones the shift makes rare. Cannot be combined
  // with antithetic.
  bool importance_sampling = false;
  double importance_shift = std::numeric_limits<double>::quiet_NaN();

  // With importance_sampling: a mixture of shifts, one per design point of the
  // loss region (loss_shift_mixture), instead of one shift along the P&L
  // gradient, fitted to the deepest confidence by fit_shift_mixture (three
  // pilot stages of kPilotPaths paths). For books whose loss region is curved
  // or comes from several directions, such as short positions over long
  // horizons. Cannot be combined with an explicit importance_shift.
  bool shift_mixture = false;
  MixtureFit mixture_fit{};

  TailMemory tail_memory = TailMemory::automatic;
};

namespace detail {

// Throws std::invalid_argument for option combinations simulate_risk rejects.
inline void check_risk_options(const CorrelatedGbm& model, const Portfolio& pf,
                               std::uint64_t n_paths, const RiskOptions& opt) {
  check_portfolio(model, pf, "simulate_risk");
  if (opt.antithetic && n_paths % 2 != 0)
    throw std::invalid_argument("simulate_risk: antithetic pairs need an even path count");
  if (opt.antithetic && opt.importance_sampling)
    throw std::invalid_argument("simulate_risk: antithetic and importance sampling do not combine");
  if (opt.shift_mixture && !std::isnan(opt.importance_shift))
    throw std::invalid_argument("simulate_risk: a shift mixture places its own shifts");
}

// The shifts an importance-sampled run draws from: one along the P&L gradient
// (opt.importance_shift standard deviations, by default Phi^-1 of the deepest
// confidence), or the fitted mixture.
[[nodiscard]] inline ShiftMixture risk_shifts(const CorrelatedGbm& model, const Portfolio& pf,
                                              std::span<const double> confidences,
                                              std::uint64_t seed, ThreadPool* pool,
                                              const RiskOptions& opt) {
  double deepest = 0.5;
  for (double c : confidences) deepest = std::max(deepest, c);
  if (opt.shift_mixture && !confidences.empty())
    return fit_shift_mixture(model, pf, deepest, seed, pool, opt.mixture_fit);
  const double sd = std::isnan(opt.importance_shift) ? norm_inv(deepest) : opt.importance_shift;
  return ShiftMixture({loss_shift(model, pf, sd)}, {1.0});
}

// Runs f(b) for every sample block b, on `pool` if given.
template <class F>
void for_each_sample_block(ThreadPool* pool, F&& f) {
  if (pool != nullptr) {
    pool->parallel_for(static_cast<std::size_t>(kSampleBlocks),
                       [&](std::size_t b) { f(std::uint64_t{b}); });
  } else {
    for (std::uint64_t b = 0; b < kSampleBlocks; ++b) f(b);
  }
}

// The moments one chunk of a plain or antithetic run contributes.
struct ChunkPart {
  Moments values;
  Moments pair_means;
};

inline void merge_parts(ChunkPart& total, const ChunkPart& part) {
  total.values.merge(part.values);
  total.pair_means.merge(part.pair_means);
}

// Simulates the paths (or antithetic pairs) of `r` into `slice` and measures them.
[[nodiscard]] inline ChunkPart simulate_chunk(const CorrelatedGbm& model, const Portfolio& pf,
                                              std::uint64_t seed, bool antithetic, PathRange r,
                                              std::span<double> slice) {
  ChunkPart part;
  LaneMoments values;
  if (!antithetic) {
    simulate_pnl(model, pf, seed, r.first, r.last, slice);
    values.add(slice.data(), slice.size());
  } else {
    simulate_pnl_antithetic(model, pf, seed, r.first, r.last, slice);
    values.add(slice.data(), slice.size());
    LaneMoments means;
    double m[kBatch];
    for (std::size_t i = 0; i < slice.size() / 2;) {
      const std::size_t k = std::min(kBatch, slice.size() / 2 - i);
      for (std::size_t j = 0; j < k; ++j) m[j] = 0.5 * (slice[2 * (i + j)] + slice[2 * (i + j) + 1]);
      means.add(m, k);
      i += k;
    }
    part.pair_means = means.total();
  }
  part.values = values.total();
  return part;
}

// Moves the vectors `parts[i].*member` into one, in order, releasing each part's
// as it goes so the values are not held twice.
template <class T, class Part, class Get>
[[nodiscard]] std::vector<T> concatenate(std::vector<Part>& parts, Get&& get) {
  if (parts.size() == 1) return std::move(get(parts[0]));
  std::size_t total = 0;
  for (Part& p : parts) total += get(p).size();
  std::vector<T> out;
  out.reserve(total);
  for (Part& p : parts) {
    std::vector<T>& v = get(p);
    out.insert(out.end(), v.begin(), v.end());
    std::vector<T>().swap(v);
  }
  return out;
}

}  // namespace detail

// ---------------------------------------------------------------- sharded runs
//
// A run's paths (or antithetic pairs) are cut into chunks (mcr/parallel.hpp), and
// everything simulate_risk reports is a fold over the chunks in chunk order. A
// run can therefore be split into shards, contiguous chunk ranges simulated
// anywhere (other threads, processes or machines): each shard returns its
// per-chunk partial results, the merge folds them in chunk order, and the
// report has the same bits as one process. In three steps:
//
//   plan_risk          what every shard shares: tail sizes, the pivot or the
//                      brackets (read off the simulated sample blocks), and the
//                      shift mixture. A function of the run's inputs alone, so
//                      each process can compute it for itself.
//   run_risk_shard     simulates a chunk range: per-chunk moments and the values
//                      at or below the pivot, or with importance sampling the
//                      per-chunk weight below each bracket and the values inside.
//   merge_risk_shards  folds the shards, given in any order, into the report.
//                      If the pivot or a bracket missed (essentially never), it
//                      says which; widen_plan opens them up and the shards run
//                      again.
//
// simulate_risk's bounded mode is these three steps with a single shard.

struct ChunkRange {
  std::uint64_t first = 0;
  std::uint64_t last = 0;
};

struct RiskPlan {
  std::uint64_t n_paths = 0;
  std::uint64_t seed = 0;
  std::vector<double> confidences;
  bool antithetic = false;
  bool importance_sampling = false;
  std::uint64_t units = 0;   // what chunks cut: paths, or pairs with antithetic
  std::uint64_t chunks = 0;  // chunk_count(units)
  // Plain and antithetic runs.
  std::vector<std::uint64_t> sizes;  // tail size per confidence
  std::uint64_t m_max = 0;
  double pivot = 0.0;  // values at or below it are kept: +inf keeps all, -inf none
  // Importance sampling.
  ShiftMixture mix;
  std::vector<detail::Bracket> brackets;  // per confidence; (-inf, inf) = everything
};

// Below-bracket sums of one chunk (see detail::WeightedSplit).
struct BelowSums {
  double w = 0.0;
  double wx = 0.0;
  std::uint64_t count = 0;
};

struct RiskShard {
  ChunkRange chunks;
  std::vector<Moments> values;      // per chunk; empty with importance sampling
  std::vector<Moments> pair_means;  // per chunk with antithetic pairs, else empty
  std::vector<double> kept;         // values at or below the pivot, in chunk order
  std::vector<std::vector<BelowSums>> below;  // importance sampling: [confidence][chunk]
  std::vector<std::vector<detail::WeightedValue>> inside;  // [confidence], in chunk order
};

struct RiskMerge {
  RiskReport report;                // final only if `missed` is empty
  std::vector<std::size_t> missed;  // confidences whose pivot or bracket missed
};

// Plans a run with the arguments simulate_risk takes (opt.tail_memory is
// ignored). With a pool, the sample blocks and any mixture fit run on it; the
// plan is the same either way. Throws what simulate_risk throws for bad input.
[[nodiscard]] inline RiskPlan plan_risk(const CorrelatedGbm& model, const Portfolio& pf,
                                        std::uint64_t n_paths, std::uint64_t seed,
                                        std::span<const double> confidences,
                                        ThreadPool* pool = nullptr, const RiskOptions& opt = {}) {
  detail::check_risk_options(model, pf, n_paths, opt);
  constexpr double kInf = std::numeric_limits<double>::infinity();
  RiskPlan plan;
  plan.n_paths = n_paths;
  plan.seed = seed;
  plan.confidences.assign(confidences.begin(), confidences.end());
  plan.antithetic = opt.antithetic;
  plan.importance_sampling = opt.importance_sampling;
  plan.units = opt.antithetic ? n_paths / 2 : n_paths;
  plan.chunks = chunk_count(plan.units);
  const bool sampled = !confidences.empty() && n_paths >= detail::kMinSampled;

  if (!opt.importance_sampling) {
    for (double c : confidences) {
      plan.sizes.push_back(tail_size(n_paths, c));
      plan.m_max = std::max(plan.m_max, plan.sizes.back());
    }
    if (confidences.empty()) {
      plan.pivot = -kInf;
    } else if (sampled && plan.m_max <= n_paths / 4) {
      std::vector<double> sample(static_cast<std::size_t>(detail::kMinSampled));
      detail::for_each_sample_block(pool, [&](std::uint64_t b) {
        const std::uint64_t first = detail::sample_start(b, n_paths);
        const std::span<double> dst(sample.data() + b * kBatch, kBatch);
        if (opt.antithetic)
          simulate_pnl_antithetic(model, pf, seed, first / 2, (first + kBatch) / 2, dst);
        else
          simulate_pnl(model, pf, seed, first, first + kBatch, dst);
      });
      plan.pivot = detail::tail_pivot(sample, n_paths, plan.m_max);
    } else {
      plan.pivot = kInf;
    }
    return plan;
  }

  for (double c : confidences)
    if (!(c > 0.0 && c < 1.0))
      throw std::invalid_argument("simulate_risk: confidence must be in (0, 1)");
  if (!confidences.empty() && n_paths == 0)
    throw std::invalid_argument("simulate_risk: no paths");
  plan.mix = detail::risk_shifts(model, pf, confidences, seed, pool, opt);
  if (sampled) {
    std::vector<double> sx(static_cast<std::size_t>(detail::kMinSampled));
    std::vector<double> sw(static_cast<std::size_t>(detail::kMinSampled));
    detail::for_each_sample_block(pool, [&](std::uint64_t b) {
      const std::uint64_t first = detail::sample_start(b, n_paths);
      simulate_pnl_shifted(model, pf, plan.mix, seed, first, first + kBatch,
                           std::span<double>(sx.data() + b * kBatch, kBatch),
                           std::span<double>(sw.data() + b * kBatch, kBatch));
    });
    std::vector<detail::WeightedValue> sample;
    sample.reserve(sx.size());
    for (std::size_t i = 0; i < sx.size(); ++i) sample.push_back({sx[i], sw[i]});
    plan.brackets = detail::weighted_brackets(sample, n_paths, confidences);
  } else {
    plan.brackets.assign(confidences.size(), {-kInf, kInf});
  }
  return plan;
}

// Shard i of k: chunks [floor(chunks i / k), floor(chunks (i + 1) / k)). Throws
// std::invalid_argument unless i < k <= 2^32.
[[nodiscard]] inline ChunkRange shard_chunks(const RiskPlan& plan, std::uint64_t i,
                                             std::uint64_t k) {
  if (!(i < k) || k > (std::uint64_t{1} << 32))
    throw std::invalid_argument("shard_chunks: need shard < shard count <= 2^32");
  // floor(chunks j / k) without overflowing: chunks = q k + r.
  const std::uint64_t q = plan.chunks / k, r = plan.chunks % k;
  const auto at = [&](std::uint64_t j) { return q * j + r * j / k; };
  return {at(i), at(i + 1)};
}

// Simulates chunks [range.first, range.last) of a planned run, on `pool` if
// given (the result is the same either way). The model and portfolio must be
// the ones the plan was made with.
[[nodiscard]] inline RiskShard run_risk_shard(const CorrelatedGbm& model, const Portfolio& pf,
                                              const RiskPlan& plan, ChunkRange range,
                                              ThreadPool* pool = nullptr) {
  if (range.first > range.last || range.last > plan.chunks)
    throw std::invalid_argument("run_risk_shard: chunk range outside the run");
  struct Part {
    detail::ChunkPart moments;
    std::vector<double> kept;
    std::vector<detail::WeightedSplit> splits;
  };
  const auto count = static_cast<std::size_t>(range.last - range.first);
  std::vector<Part> parts(count);
  const std::size_t k_conf = plan.confidences.size();

  auto body = [&](std::size_t j) {
    const PathRange r = chunk_range(range.first + j, plan.units);
    Part& part = parts[j];
    if (!plan.importance_sampling) {
      const std::uint64_t per = plan.antithetic ? 2 : 1;
      const auto n = static_cast<std::size_t>(per * (r.last - r.first));
      const auto scratch = std::make_unique_for_overwrite<double[]>(n);
      const std::span<double> slice(scratch.get(), n);
      part.moments = detail::simulate_chunk(model, pf, plan.seed, plan.antithetic, r, slice);
      for (double v : slice)
        if (v <= plan.pivot) part.kept.push_back(v);
    } else {
      const auto n = static_cast<std::size_t>(r.last - r.first);
      const auto x = std::make_unique_for_overwrite<double[]>(n);
      const auto w = std::make_unique_for_overwrite<double[]>(n);
      simulate_pnl_shifted(model, pf, plan.mix, plan.seed, r.first, r.last,
                           std::span<double>(x.get(), n), std::span<double>(w.get(), n));
      part.splits.resize(k_conf);
      for (std::size_t k = 0; k < k_conf; ++k)
        detail::split_into(part.splits[k], x.get(), w.get(), n, plan.brackets[k].lo,
                           plan.brackets[k].hi);
    }
  };
  if (pool != nullptr) {
    pool->parallel_for(count, body);
  } else {
    for (std::size_t j = 0; j < count; ++j) body(j);
  }

  RiskShard shard;
  shard.chunks = range;
  if (!plan.importance_sampling) {
    shard.values.reserve(count);
    for (const Part& p : parts) shard.values.push_back(p.moments.values);
    if (plan.antithetic) {
      shard.pair_means.reserve(count);
      for (const Part& p : parts) shard.pair_means.push_back(p.moments.pair_means);
    }
    shard.kept = detail::concatenate<double>(parts, [](Part& p) -> auto& { return p.kept; });
  } else {
    shard.below.assign(k_conf, std::vector<BelowSums>(count));
    shard.inside.resize(k_conf);
    for (std::size_t k = 0; k < k_conf; ++k) {
      for (std::size_t j = 0; j < count; ++j) {
        const detail::WeightedSplit& s = parts[j].splits[k];
        shard.below[k][j] = {s.below_w, s.below_wx, s.below_count};
      }
      shard.inside[k] = detail::concatenate<detail::WeightedValue>(
          parts, [k](Part& p) -> auto& { return p.splits[k].inside; });
    }
  }
  return shard;
}

// Folds the shards of a planned run, given in any order, into its report. The
// shards must cover every chunk exactly once (std::invalid_argument otherwise).
// Consumes the shards' values as it goes.
[[nodiscard]] inline RiskMerge merge_risk_shards(const RiskPlan& plan,
                                                 std::vector<RiskShard> shards) {
  std::sort(shards.begin(), shards.end(), [](const RiskShard& a, const RiskShard& b) {
    return a.chunks.first != b.chunks.first ? a.chunks.first < b.chunks.first
                                            : a.chunks.last < b.chunks.last;  // empty first
  });
  const std::size_t k_conf = plan.confidences.size();
  std::uint64_t next = 0;
  for (const RiskShard& s : shards) {
    const std::uint64_t count = s.chunks.last - s.chunks.first;
    bool ok = s.chunks.first == next && s.chunks.last >= s.chunks.first;
    if (!plan.importance_sampling) {
      ok = ok && s.values.size() == count &&
           s.pair_means.size() == (plan.antithetic ? count : 0) && s.below.empty();
    } else {
      ok = ok && s.values.empty() && s.kept.empty() && s.below.size() == k_conf &&
           s.inside.size() == k_conf;
      for (const auto& b : s.below) ok = ok && b.size() == count;
    }
    if (!ok)
      throw std::invalid_argument(
          "merge_risk_shards: shards must cover every chunk of the run exactly once");
    next = s.chunks.last;
  }
  if (next != plan.chunks)
    throw std::invalid_argument(
        "merge_risk_shards: shards must cover every chunk of the run exactly once");

  RiskMerge out;
  RiskReport& report = out.report;
  if (!plan.importance_sampling) {
    Moments values;
    Moments pair_means;
    for (const RiskShard& s : shards) {
      for (const Moments& m : s.values) values.merge(m);
      for (const Moments& m : s.pair_means) pair_means.merge(m);
    }
    report.pnl = values;
    report.mean_std_error = plan.antithetic ? pair_means.std_error() : values.std_error();
    std::vector<double> kept = detail::concatenate<double>(
        shards, [](RiskShard& s) -> auto& { return s.kept; });
    report.tail_values_kept = kept.size();
    if (k_conf == 0) return out;
    if (kept.size() < plan.m_max) {
      for (std::size_t k = 0; k < k_conf; ++k) out.missed.push_back(k);
      return out;
    }
    for (std::size_t k = 0; k < k_conf; ++k)
      report.tails.push_back(detail::tail_from(kept, plan.sizes[k], plan.confidences[k]));
    return out;
  }

  report.mean_std_error = std::numeric_limits<double>::quiet_NaN();
  report.shift_components = plan.mix.size();
  report.tails.resize(k_conf);
  for (std::size_t k = 0; k < k_conf; ++k) {
    detail::WeightedSplit s;
    for (const RiskShard& shard : shards)
      for (const BelowSums& b : shard.below[k]) {
        s.below_w += b.w;
        s.below_wx += b.wx;
        s.below_count += b.count;
      }
    s.inside = detail::concatenate<detail::WeightedValue>(
        shards, [k](RiskShard& sh) -> auto& { return sh.inside[k]; });
    report.tail_values_kept += s.inside.size();
    if (!detail::weighted_tail_from(s, plan.brackets[k], plan.n_paths, plan.confidences[k],
                                    report.tails[k]))
      out.missed.push_back(k);
  }
  return out;
}

// Opens up what missed, for running the shards again: the pivot to +inf (keep
// every value), or each missed confidence's bracket to everything. The next
// merge cannot miss those.
inline void widen_plan(RiskPlan& plan, std::span<const std::size_t> missed) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  if (missed.empty()) return;
  if (!plan.importance_sampling) {
    plan.pivot = kInf;
    return;
  }
  for (std::size_t k : missed) {
    if (k >= plan.brackets.size()) throw std::invalid_argument("widen_plan: no such confidence");
    plan.brackets[k] = {-kInf, kInf};
  }
}

// Simulates n_paths of portfolio P&L and measures them. VaR and CVaR need the
// tail of the P&L, so a full run (opt.tail_memory) holds every value in memory
// (8 bytes per path, 16 with importance sampling), left uninitialised so the
// workers touch its pages first, in parallel; a bounded run is plan_risk,
// run_risk_shard over every chunk and merge_risk_shards, and holds only the
// values near or past the deepest VaR, with the same result. With a pool,
// simulation, moments and the tail filter all run in parallel. Throws
// std::invalid_argument for an odd n_paths with antithetic pairs, or a
// confidence outside (0, 1).
[[nodiscard]] inline RiskReport simulate_risk(const CorrelatedGbm& model, const Portfolio& pf,
                                              std::uint64_t n_paths, std::uint64_t seed,
                                              std::span<const double> confidences,
                                              ThreadPool* pool = nullptr, RiskOptions opt = {}) {
  detail::check_risk_options(model, pf, n_paths, opt);
  const bool bounded =
      opt.tail_memory == TailMemory::bounded ||
      (opt.tail_memory == TailMemory::automatic && n_paths >= kBoundedTailFrom);
  if (bounded) {
    const RiskPlan plan = plan_risk(model, pf, n_paths, seed, confidences, pool, opt);
    // Bound only where the plan sampled a pivot or brackets; otherwise a shard
    // would keep everything, less compactly than the full run below.
    const bool sampled = plan.importance_sampling
                             ? !confidences.empty() && n_paths >= detail::kMinSampled
                             : std::isfinite(plan.pivot);
    if (sampled) {
      std::vector<RiskShard> shards;
      shards.push_back(run_risk_shard(model, pf, plan, {0, plan.chunks}, pool));
      RiskMerge merged = merge_risk_shards(plan, std::move(shards));
      if (merged.missed.empty()) return std::move(merged.report);
      // A miss: the full run below gives the same bits.
    }
  }

  RiskReport report;
  if (opt.importance_sampling) {
    for (double c : confidences)
      if (!(c > 0.0 && c < 1.0))
        throw std::invalid_argument("simulate_risk: confidence must be in (0, 1)");
    const ShiftMixture mix = detail::risk_shifts(model, pf, confidences, seed, pool, opt);
    const auto n = static_cast<std::size_t>(n_paths);
    const auto values = std::make_unique_for_overwrite<double[]>(n);
    const auto weights = std::make_unique_for_overwrite<double[]>(n);
    const std::span<double> x(values.get(), n);
    const std::span<double> w(weights.get(), n);
    simulate_pnl_shifted(model, pf, mix, seed, 0, n_paths, x, w, pool);
    report.shift_components = mix.size();
    report.mean_std_error = std::numeric_limits<double>::quiet_NaN();
    report.tails = weighted_tail_risks(x, w, confidences, pool);
    report.tail_values_kept = n_paths;
    return report;
  }

  for (double c : confidences) (void)tail_size(n_paths, c);  // reject bad input first
  const auto buffer = std::make_unique_for_overwrite<double[]>(static_cast<std::size_t>(n_paths));
  const std::span<double> all(buffer.get(), static_cast<std::size_t>(n_paths));
  const std::uint64_t per = opt.antithetic ? 2 : 1;
  const detail::ChunkPart total = reduce_chunks<detail::ChunkPart>(
      pool, n_paths / per,
      [&](PathRange r) {
        const auto slice = all.subspan(static_cast<std::size_t>(per * r.first),
                                       static_cast<std::size_t>(per * (r.last - r.first)));
        return detail::simulate_chunk(model, pf, seed, opt.antithetic, r, slice);
      },
      detail::merge_parts);
  report.pnl = total.values;
  report.mean_std_error =
      opt.antithetic ? total.pair_means.std_error() : total.values.std_error();
  report.tails = tail_risks(all, confidences, pool);
  report.tail_values_kept = n_paths;
  return report;
}

}  // namespace mcr
