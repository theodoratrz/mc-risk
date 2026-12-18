#pragma once
// Return series: a synthetic generator with a known covariance, a covariance
// estimator, and calibration of the GBM model from a price history.
//
// The generator exists so that estimators and risk numbers can be tested
// against answers known in advance: draw returns from N(mu, Sigma) with a fixed
// seed, estimate, and compare with mu and Sigma. Row t uses Philox stream t,
// and both the generator and the estimator run over the same fixed chunks as
// the simulation (mcr/parallel.hpp), so their results are bit-identical with
// any thread count.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/parallel.hpp"
#include "mcr/philox.hpp"
#include "mcr/thread_pool.hpp"

namespace mcr {

// Streaming mean vector and covariance matrix (the multivariate Welford
// update) with a parallel merge, like Moments for one variable. Only the upper
// triangle is accumulated, so the covariance it returns is exactly symmetric
// (cholesky requires that). A default-constructed accumulator takes its
// dimension from the first observation or merge.
class CovarianceAccumulator {
 public:
  CovarianceAccumulator() = default;
  explicit CovarianceAccumulator(std::size_t dim) { resize(dim); }

  void add(std::span<const double> x) {
    if (dim_ == 0 && n_ == 0) resize(x.size());
    if (x.size() != dim_) throw std::invalid_argument("CovarianceAccumulator: size mismatch");
    ++n_;
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (std::size_t i = 0; i < dim_; ++i) {
      delta_[i] = x[i] - mean_[i];
      mean_[i] += delta_[i] * inv_n;
    }
    for (std::size_t i = 0; i < dim_; ++i)
      for (std::size_t j = i; j < dim_; ++j) c_[i * dim_ + j] += delta_[i] * (x[j] - mean_[j]);
  }

  void merge(const CovarianceAccumulator& o) {
    if (o.n_ == 0) return;
    if (n_ == 0) {
      *this = o;
      return;
    }
    if (o.dim_ != dim_) throw std::invalid_argument("CovarianceAccumulator: size mismatch");
    const double na = static_cast<double>(n_), nb = static_cast<double>(o.n_);
    const double n = na + nb;
    for (std::size_t i = 0; i < dim_; ++i) delta_[i] = o.mean_[i] - mean_[i];
    const double w = na * nb / n;
    for (std::size_t i = 0; i < dim_; ++i)
      for (std::size_t j = i; j < dim_; ++j)
        c_[i * dim_ + j] += o.c_[i * dim_ + j] + delta_[i] * delta_[j] * w;
    for (std::size_t i = 0; i < dim_; ++i) mean_[i] += delta_[i] * nb / n;
    n_ += o.n_;
  }

  [[nodiscard]] std::uint64_t count() const noexcept { return n_; }
  [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
  [[nodiscard]] const std::vector<double>& mean() const noexcept { return mean_; }

  // Unbiased sample covariance (divides by n - 1); zero with fewer than two
  // observations.
  [[nodiscard]] Matrix covariance() const {
    Matrix s(dim_, dim_);
    if (n_ < 2) return s;
    const double d = static_cast<double>(n_ - 1);
    for (std::size_t i = 0; i < dim_; ++i)
      for (std::size_t j = i; j < dim_; ++j) s(i, j) = s(j, i) = c_[i * dim_ + j] / d;
    return s;
  }

 private:
  void resize(std::size_t dim) {
    dim_ = dim;
    mean_.assign(dim, 0.0);
    delta_.assign(dim, 0.0);
    c_.assign(dim * dim, 0.0);
  }

  std::uint64_t n_ = 0;
  std::size_t dim_ = 0;
  std::vector<double> mean_;
  std::vector<double> delta_;  // scratch
  std::vector<double> c_;      // co-moment sums, upper triangle used
};

// n_obs rows of returns drawn from N(mean, covariance): row t is
// mean + L z_t, with L the Cholesky factor of `covariance` and z_t standard
// normals from Philox stream t of `seed`. Throws std::invalid_argument if
// covariance is not symmetric positive definite or sizes differ.
[[nodiscard]] inline Matrix synthetic_returns(std::span<const double> mean,
                                              const Matrix& covariance, std::uint64_t n_obs,
                                              std::uint64_t seed, ThreadPool* pool = nullptr) {
  const std::size_t n = mean.size();
  if (covariance.rows() != n || covariance.cols() != n || n == 0)
    throw std::invalid_argument("synthetic_returns: mean and covariance sizes differ");
  const Matrix l = cholesky(covariance);
  Matrix out(static_cast<std::size_t>(n_obs), n);
  for_each_chunk(pool, n_obs, [&](std::uint64_t, PathRange r) {
    std::vector<double> z(n);
    for (std::uint64_t t = r.first; t < r.last; ++t) {
      PhiloxRng rng(seed, t);
      for (double& v : z) v = rng.normal();
      const auto row = static_cast<std::size_t>(t);
      for (std::size_t i = 0; i < n; ++i) {
        double s = mean[i];
        for (std::size_t k = 0; k <= i; ++k) s += l(i, k) * z[k];
        out(row, i) = s;
      }
    }
  });
  return out;
}

// Sample mean and covariance of the rows of `returns` (one observation per
// row), over the fixed chunks: the same bits with any pool or none.
[[nodiscard]] inline CovarianceAccumulator estimate_covariance(const Matrix& returns,
                                                               ThreadPool* pool = nullptr) {
  const std::size_t n = returns.cols();
  auto acc = reduce_chunks<CovarianceAccumulator>(
      pool, returns.rows(),
      [&](PathRange r) {
        CovarianceAccumulator a(n);
        std::vector<double> row(n);
        for (std::uint64_t t = r.first; t < r.last; ++t) {
          for (std::size_t i = 0; i < n; ++i) row[i] = returns(static_cast<std::size_t>(t), i);
          a.add(row);
        }
        return a;
      },
      [](CovarianceAccumulator& total, const CovarianceAccumulator& part) { total.merge(part); });
  if (acc.dim() == 0) acc = CovarianceAccumulator(n);
  return acc;
}

// Standard deviations: the square roots of the diagonal.
[[nodiscard]] inline std::vector<double> volatilities(const Matrix& covariance) {
  std::vector<double> v(covariance.rows());
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = std::sqrt(covariance(i, i));
  return v;
}

// Correlation matrix of a covariance matrix: unit diagonal, exactly symmetric.
// Throws std::invalid_argument if a variance is not positive.
[[nodiscard]] inline Matrix correlation_from_covariance(const Matrix& covariance) {
  const std::size_t n = covariance.rows();
  if (covariance.cols() != n) throw std::invalid_argument("correlation: matrix is not square");
  const auto sd = volatilities(covariance);
  for (double s : sd)
    if (!(s > 0.0)) throw std::invalid_argument("correlation: a variance is not positive");
  Matrix c(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    c(i, i) = 1.0;
    for (std::size_t j = i + 1; j < n; ++j) c(i, j) = c(j, i) = covariance(i, j) / (sd[i] * sd[j]);
  }
  return c;
}

// Sigma_ij = rho_ij sigma_i sigma_j, computed once per pair and mirrored so the
// result is exactly symmetric (rho sigma_i sigma_j and rho sigma_j sigma_i can
// round differently). Uses the upper triangle of `correlation`.
[[nodiscard]] inline Matrix covariance_from(std::span<const double> vols,
                                            const Matrix& correlation) {
  const std::size_t n = vols.size();
  if (correlation.rows() != n || correlation.cols() != n)
    throw std::invalid_argument("covariance_from: sizes differ");
  Matrix s(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i; j < n; ++j) s(i, j) = s(j, i) = correlation(i, j) * vols[i] * vols[j];
  return s;
}

// Log returns log(p_{t+1} / p_t) of a price history with one row per date and
// one column per asset. Throws std::invalid_argument on fewer than two rows or
// a price that is not positive and finite.
[[nodiscard]] inline Matrix log_returns(const Matrix& prices) {
  if (prices.rows() < 2) throw std::invalid_argument("log_returns: need at least two prices");
  Matrix r(prices.rows() - 1, prices.cols());
  for (std::size_t t = 0; t < prices.rows(); ++t)
    for (std::size_t i = 0; i < prices.cols(); ++i)
      if (!(prices(t, i) > 0.0) || !std::isfinite(prices(t, i)))
        throw std::invalid_argument("log_returns: prices must be positive and finite");
  for (std::size_t t = 0; t + 1 < prices.rows(); ++t)
    for (std::size_t i = 0; i < prices.cols(); ++i)
      r(t, i) = std::log(prices(t + 1, i) / prices(t, i));
  return r;
}

// GBM parameters estimated from a price history sampled `periods_per_year`
// times a year (252 for trading days). With log returns of sample mean m and
// covariance S per period:
//   vol_i  = sqrt(S_ii periods_per_year)
//   drift_i = m_i periods_per_year + vol_i^2 / 2   (the GBM mu, E[S_t] = S_0 e^{mu t})
//   correlation = S scaled to a unit diagonal
//   spot_i = the last price.
// The drift estimate is very noisy (its standard error is vol / sqrt(years));
// for risk over a short horizon it matters little, and callers may override it.
struct GbmCalibration {
  std::vector<Asset> assets;
  Matrix correlation;
  std::uint64_t observations;  // returns used
};

[[nodiscard]] inline GbmCalibration calibrate_gbm(const Matrix& prices, double periods_per_year) {
  if (!(periods_per_year > 0.0))
    throw std::invalid_argument("calibrate_gbm: periods_per_year must be positive");
  const Matrix r = log_returns(prices);
  if (r.rows() < 2) throw std::invalid_argument("calibrate_gbm: need at least three prices");
  const auto est = estimate_covariance(r);
  const Matrix cov = est.covariance();
  GbmCalibration out{{}, correlation_from_covariance(cov), est.count()};
  for (std::size_t i = 0; i < prices.cols(); ++i) {
    const double vol = std::sqrt(cov(i, i) * periods_per_year);
    out.assets.push_back({prices(prices.rows() - 1, i),
                          est.mean()[i] * periods_per_year + 0.5 * vol * vol, vol});
  }
  return out;
}

}  // namespace mcr
