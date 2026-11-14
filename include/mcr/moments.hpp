#pragma once
// Streaming mean/variance accumulator (Welford) with a parallel merge (Chan et al.).
// merge() is what lets each thread accumulate its own chunk and combine them in a
// fixed order afterwards, so results stay bit-identical for any thread count.

#include <cmath>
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

}  // namespace mcr
