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

  [[nodiscard]] constexpr std::uint64_t count() const noexcept { return n_; }
  [[nodiscard]] constexpr double mean() const noexcept { return mean_; }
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

// kLanes independent Welford accumulators: the k-th value added (counting from 0)
// goes to lane k % kLanes, and total() merges the lanes in lane order. One
// accumulator is a serial chain through a division per value; independent lanes
// let the CPU overlap them. The result depends only on the sequence of values,
// not on how they were split into add() calls.
class LaneMoments {
 public:
  static constexpr std::size_t kLanes = 8;

  void add(const double* x, std::size_t n) noexcept {
    std::size_t j = 0;
    // Bring the lane cursor back to 0 so the main loop has fixed lane indices.
    for (; j < n && next_ != 0; ++j) lane_add(x[j]);
    for (; j + kLanes <= n; j += kLanes)
      for (std::size_t l = 0; l < kLanes; ++l) lanes_[l].add(x[j + l]);
    for (; j < n; ++j) lane_add(x[j]);
  }

  [[nodiscard]] Moments total() const noexcept {
    Moments t;
    for (const Moments& l : lanes_) t.merge(l);
    return t;
  }

 private:
  void lane_add(double x) noexcept {
    lanes_[next_].add(x);
    next_ = (next_ + 1) % kLanes;
  }

  std::array<Moments, kLanes> lanes_{};
  std::size_t next_ = 0;
};

}  // namespace mcr
