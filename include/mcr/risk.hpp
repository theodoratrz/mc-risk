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

// VaR and CVaR at each confidence (results in request order) without touching
// `pnl`, bit-identical to tail_risk on a copy. `pnl` must not contain NaN.
//
// Rather than select over all n values, it keeps only candidates: values at or
// below a pivot taken from a fixed sample, slightly past the deepest quantile
// requested. The candidates include the m smallest values whenever there are at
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
  constexpr std::uint64_t kMinFiltered = 4 * kPathsPerChunk;
  if (confidences.empty() || n < kMinFiltered || m_max > n / 4) {
    std::vector<double> copy(pnl.begin(), pnl.end());
    measure(copy);
    return out;
  }

  // Pivot: in a sample of every stride-th value, the order statistic at 1.25x
  // the deepest tail fraction plus 64. Its sampling error is a few percent of
  // that, so falling short of m_max candidates essentially never happens.
  constexpr std::uint64_t kSample = 1 << 16;
  const std::uint64_t stride = std::max<std::uint64_t>(1, n / kSample);
  std::vector<double> sample;
  sample.reserve(static_cast<std::size_t>(n / stride + 1));
  for (std::uint64_t i = 0; i < n; i += stride) sample.push_back(pnl[i]);
  const double frac = static_cast<double>(m_max) / static_cast<double>(n);
  const auto pos = std::min<std::size_t>(
      sample.size() - 1,
      static_cast<std::size_t>(1.25 * frac * static_cast<double>(sample.size())) + 64);
  std::nth_element(sample.begin(), sample.begin() + static_cast<std::ptrdiff_t>(pos), sample.end());
  const double pivot = sample[pos];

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

[[nodiscard]] inline WeightedSplit split_weighted(std::span<const double> x,
                                                  std::span<const double> w, double lo, double hi,
                                                  ThreadPool* pool) {
  return reduce_chunks<WeightedSplit>(
      pool, x.size(),
      [&](PathRange r) {
        WeightedSplit s;
        for (std::uint64_t i = r.first; i < r.last; ++i) {
          if (x[i] < lo) {
            s.below_w += w[i];
            s.below_wx = math::muladd(w[i], x[i], s.below_wx);
            ++s.below_count;
          } else if (x[i] <= hi) {
            s.inside.push_back({x[i], w[i]});
          }
        }
        return s;
      },
      [](WeightedSplit& total, const WeightedSplit& part) {
        total.below_w += part.below_w;
        total.below_wx += part.below_wx;
        total.below_count += part.below_count;
        total.inside.insert(total.inside.end(), part.inside.begin(), part.inside.end());
      });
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

}  // namespace detail

// VaR and CVaR at each confidence (in request order) of the weighted sample
// (pnl[i], weight[i]), as defined at the top of this file; tail_size is the
// number of values at or beyond VaR. Neither span is modified, and the result
// is the same for any pool. Throws std::invalid_argument on empty or mismatched
// spans or a confidence outside (0, 1). Values and weights must not be NaN, and
// weights must be non-negative.
//
// It never sorts the whole sample. For each confidence a bracket around VaR is
// read off a fixed sample of every stride-th value (where the sample's own F is
// within 10% of 1 - alpha, widened by 64 values each way; the sample's error
// there measured about 1%, so this rarely misses); one parallel pass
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
  const double nd = static_cast<double>(n);
  const double slack = 4.0 * std::numeric_limits<double>::epsilon() * nd;
  constexpr double kInf = std::numeric_limits<double>::infinity();

  auto whole = [&](double c) {
    detail::WeightedSplit s = detail::split_weighted(pnl, weight, -kInf, kInf, pool);
    std::sort(s.inside.begin(), s.inside.end());
    TailRisk t{};
    (void)detail::walk_weighted(s, nd * (1.0 - c), slack, true, c, t);
    return t;
  };

  std::vector<TailRisk> out;
  out.reserve(confidences.size());
  constexpr std::uint64_t kMinBracketed = 4 * kPathsPerChunk;
  if (n < kMinBracketed) {
    for (double c : confidences) out.push_back(whole(c));
    return out;
  }

  constexpr std::uint64_t kSample = 1 << 16;
  const std::uint64_t stride = std::max<std::uint64_t>(1, n / kSample);
  std::vector<detail::WeightedValue> sample;
  sample.reserve(static_cast<std::size_t>(n / stride + 1));
  for (std::uint64_t i = 0; i < n; i += stride) sample.push_back({pnl[i], weight[i]});
  std::sort(sample.begin(), sample.end());
  std::vector<double> cum(sample.size());
  double acc = 0.0;
  for (std::size_t i = 0; i < sample.size(); ++i) cum[i] = acc += sample[i].w;
  const double per_value = static_cast<double>(sample.size()) / nd;  // sample F = cum / sample size

  for (double c : confidences) {
    const double target = nd * (1.0 - c);
    // First sample index whose F reaches `mass`, as a fraction of target.
    auto index_at = [&](double fraction) {
      const double want = fraction * target * per_value;
      return static_cast<std::size_t>(std::lower_bound(cum.begin(), cum.end(), want) - cum.begin());
    };
    const std::size_t lo_i = index_at(0.9);
    const std::size_t hi_i = index_at(1.1);
    const double lo = lo_i < 64 ? -kInf : sample[lo_i - 64].x;
    const double hi = hi_i + 64 >= sample.size() ? kInf : sample[hi_i + 64].x;
    detail::WeightedSplit s = detail::split_weighted(pnl, weight, lo, hi, pool);
    std::sort(s.inside.begin(), s.inside.end());
    TailRisk t{};
    const bool full = lo == -kInf && hi == kInf;
    if (detail::walk_weighted(s, target, slack, full, c, t))
      out.push_back(t);
    else
      out.push_back(whole(c));
  }
  return out;
}

struct RiskReport {
  Moments pnl;                  // P&L distribution: per-chunk in path order, chunks merged in
                                // order; empty with importance sampling
  double mean_std_error = 0.0;  // standard error of pnl.mean(); with antithetic pairs,
                                // computed from the pair means (paired values are not
                                // independent); NaN with importance sampling
  std::vector<TailRisk> tails;  // one per requested confidence, in request order
};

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
};

namespace detail {

[[nodiscard]] inline RiskReport simulate_risk_shifted(const CorrelatedGbm& model,
                                                      const Portfolio& pf, std::uint64_t n_paths,
                                                      std::uint64_t seed,
                                                      std::span<const double> confidences,
                                                      ThreadPool* pool, const RiskOptions& opt) {
  double sd = opt.importance_shift;
  if (std::isnan(sd)) {
    double top = 0.5;
    for (double c : confidences) top = std::max(top, c);
    sd = norm_inv(top);
  }
  const MeanShift ms = loss_shift(model, pf, sd);
  const auto n = static_cast<std::size_t>(n_paths);
  const auto values = std::make_unique_for_overwrite<double[]>(n);
  const auto weights = std::make_unique_for_overwrite<double[]>(n);
  const std::span<double> x(values.get(), n);
  const std::span<double> w(weights.get(), n);
  simulate_pnl_shifted(model, pf, ms, seed, 0, n_paths, x, w, pool);
  RiskReport report;
  report.mean_std_error = std::numeric_limits<double>::quiet_NaN();
  report.tails = weighted_tail_risks(x, w, confidences, pool);
  return report;
}

}  // namespace detail

// Simulates n_paths of portfolio P&L and measures them. Holds all P&L samples
// in memory (8 bytes per path) because the quantile needs them; the buffer is
// left uninitialised so the workers touch its pages first, in parallel. With a
// pool, simulation, moments and the tail filter all run in parallel. Throws
// std::invalid_argument for an odd n_paths with antithetic pairs.
[[nodiscard]] inline RiskReport simulate_risk(const CorrelatedGbm& model, const Portfolio& pf,
                                              std::uint64_t n_paths, std::uint64_t seed,
                                              std::span<const double> confidences,
                                              ThreadPool* pool = nullptr, RiskOptions opt = {}) {
  if (opt.antithetic && n_paths % 2 != 0)
    throw std::invalid_argument("simulate_risk: antithetic pairs need an even path count");
  if (opt.antithetic && opt.importance_sampling)
    throw std::invalid_argument("simulate_risk: antithetic and importance sampling do not combine");
  if (opt.importance_sampling) return detail::simulate_risk_shifted(model, pf, n_paths, seed,
                                                                   confidences, pool, opt);
  const auto buffer = std::make_unique_for_overwrite<double[]>(static_cast<std::size_t>(n_paths));
  const std::span<double> all(buffer.get(), static_cast<std::size_t>(n_paths));
  RiskReport report;
  if (!opt.antithetic) {
    report.pnl = reduce_chunks<Moments>(
        pool, n_paths,
        [&](PathRange r) {
          const auto slice = all.subspan(static_cast<std::size_t>(r.first),
                                         static_cast<std::size_t>(r.last - r.first));
          simulate_pnl(model, pf, seed, r.first, r.last, slice);
          LaneMoments local;
          local.add(slice.data(), slice.size());
          return local.total();
        },
        [](Moments& total, const Moments& part) { total.merge(part); });
    report.mean_std_error = report.pnl.std_error();
  } else {
    struct Parts {
      Moments values;
      Moments pair_means;
    };
    const Parts parts = reduce_chunks<Parts>(
        pool, n_paths / 2,
        [&](PathRange r) {
          const auto slice = all.subspan(static_cast<std::size_t>(2 * r.first),
                                         static_cast<std::size_t>(2 * (r.last - r.first)));
          simulate_pnl_antithetic(model, pf, seed, r.first, r.last, slice);
          LaneMoments values;
          values.add(slice.data(), slice.size());
          LaneMoments means;
          double m[kBatch];
          for (std::size_t i = 0; i < slice.size() / 2;) {
            const std::size_t k = std::min(kBatch, slice.size() / 2 - i);
            for (std::size_t j = 0; j < k; ++j) m[j] = 0.5 * (slice[2 * (i + j)] + slice[2 * (i + j) + 1]);
            means.add(m, k);
            i += k;
          }
          return Parts{values.total(), means.total()};
        },
        [](Parts& total, const Parts& part) {
          total.values.merge(part.values);
          total.pair_means.merge(part.pair_means);
        });
    report.pnl = parts.values;
    report.mean_std_error = parts.pair_means.std_error();
  }
  report.tails = tail_risks(all, confidences, pool);
  return report;
}

}  // namespace mcr
