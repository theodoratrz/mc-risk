#pragma once
// Streaming mean/variance accumulator (Welford) with a parallel merge (Chan et al.).
// merge() is what lets each thread accumulate its own chunk and combine them in a
// fixed order afterwards, so results stay bit-identical for any thread count.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mcr {

class Moments {
 public:
  constexpr void add(double x) noexcept {
    ++n_;
    const double d = x - mean_;
    mean_ += d / static_cast<double>(n_);
    m2_ += d * (x - mean_);
  }

  constexpr void merge(const Moments& o) noexcept {
    if (o.n_ == 0) return;
    if (n_ == 0) {
      *this = o;
      return;
    }
    const double na = static_cast<double>(n_);
    const double nb = static_cast<double>(o.n_);
    const double n = na + nb;
    const double d = o.mean_ - mean_;
    mean_ += d * nb / n;
    m2_ += o.m2_ + d * d * na * nb / n;
    n_ += o.n_;
  }

  // A Moments with exactly this state, as count(), mean() and m2() give it: for
  // moving partial results between processes without changing their bits.
  [[nodiscard]] static constexpr Moments from_state(std::uint64_t n, double mean,
                                                    double m2) noexcept {
    Moments m;
    m.n_ = n;
    m.mean_ = mean;
    m.m2_ = m2;
    return m;
  }

  [[nodiscard]] constexpr std::uint64_t count() const noexcept { return n_; }
  [[nodiscard]] constexpr double mean() const noexcept { return mean_; }
  // Sum of squared deviations from the mean.
  [[nodiscard]] constexpr double m2() const noexcept { return m2_; }
  // Unbiased sample variance.
  [[nodiscard]] constexpr double variance() const noexcept {
    return n_ > 1 ? m2_ / static_cast<double>(n_ - 1) : 0.0;
  }
  // Standard error of the mean.
  [[nodiscard]] double std_error() const noexcept {
    return n_ > 1 ? std::sqrt(variance() / static_cast<double>(n_)) : 0.0;
  }

 private:
  std::uint64_t n_ = 0;
  double mean_ = 0.0;
  double m2_ = 0.0;
};

// Streaming means, variances and covariance of pairs (x, y): the bivariate
// Welford update, with the same kind of parallel merge as Moments. Used for
// control variates, where y is the estimand and x the control.
class CoMoments {
 public:
  constexpr void add(double x, double y) noexcept {
    ++n_;
    const double n = static_cast<double>(n_);
    const double dx = x - mean_x_;
    const double dy = y - mean_y_;
    mean_x_ += dx / n;
    mean_y_ += dy / n;
    m2x_ += dx * (x - mean_x_);
    m2y_ += dy * (y - mean_y_);
    cxy_ += dx * (y - mean_y_);
  }

  constexpr void merge(const CoMoments& o) noexcept {
    if (o.n_ == 0) return;
    if (n_ == 0) {
      *this = o;
      return;
    }
    const double na = static_cast<double>(n_);
    const double nb = static_cast<double>(o.n_);
    const double n = na + nb;
    const double dx = o.mean_x_ - mean_x_;
    const double dy = o.mean_y_ - mean_y_;
    const double w = na * nb / n;
    mean_x_ += dx * nb / n;
    mean_y_ += dy * nb / n;
    m2x_ += o.m2x_ + dx * dx * w;
    m2y_ += o.m2y_ + dy * dy * w;
    cxy_ += o.cxy_ + dx * dy * w;
    n_ += o.n_;
  }

  [[nodiscard]] constexpr std::uint64_t count() const noexcept { return n_; }
  [[nodiscard]] constexpr double mean_x() const noexcept { return mean_x_; }
  [[nodiscard]] constexpr double mean_y() const noexcept { return mean_y_; }
  // Sums of squared and cross deviations from the means (not divided by n).
  [[nodiscard]] constexpr double sxx() const noexcept { return m2x_; }
  [[nodiscard]] constexpr double syy() const noexcept { return m2y_; }
  [[nodiscard]] constexpr double sxy() const noexcept { return cxy_; }

 private:
  std::uint64_t n_ = 0;
  double mean_x_ = 0.0;
  double mean_y_ = 0.0;
  double m2x_ = 0.0;
  double m2y_ = 0.0;
  double cxy_ = 0.0;
};

// kLanes independent accumulators: the k-th value (or pair) added, counting
// from 0, goes to lane k % kLanes, and total() merges the lanes in lane order.
// One accumulator is a serial chain through a division per value; independent
// lanes let the CPU overlap them. The result depends only on the sequence of
// values, not on how they were split into add() calls.
template <class Acc>
class LaneAccumulator {
 public:
  static constexpr std::size_t kLanes = 8;

  // Adds n values (Moments: one array) or pairs (CoMoments: x and y arrays).
  template <class... Arrays>
  void add_n(std::size_t n, const Arrays*... xs) noexcept {
    std::size_t j = 0;
    // Bring the lane cursor back to 0 so the main loop has fixed lane indices.
    for (; j < n && next_ != 0; ++j) lane_add(xs[j]...);
    for (; j + kLanes <= n; j += kLanes)
      for (std::size_t l = 0; l < kLanes; ++l) lanes_[l].add(xs[j + l]...);
    for (; j < n; ++j) lane_add(xs[j]...);
  }

  [[nodiscard]] Acc total() const noexcept {
    Acc t;
    for (const Acc& l : lanes_) t.merge(l);
    return t;
  }

 private:
  template <class... Values>
  void lane_add(Values... v) noexcept {
    lanes_[next_].add(v...);
    next_ = (next_ + 1) % kLanes;
  }

  std::array<Acc, kLanes> lanes_{};
  std::size_t next_ = 0;
};

class LaneMoments : public LaneAccumulator<Moments> {
 public:
  void add(const double* x, std::size_t n) noexcept { add_n(n, x); }
};

class LaneCoMoments : public LaneAccumulator<CoMoments> {
 public:
  void add(const double* x, const double* y, std::size_t n) noexcept { add_n(n, x, y); }
};

}  // namespace mcr
