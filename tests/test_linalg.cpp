#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "mcr/linalg.hpp"

namespace {

mcr::Matrix from_rows(std::size_t n, std::initializer_list<double> v) {
  mcr::Matrix m(n, n);
  std::size_t k = 0;
  for (double x : v) {
    m(k / n, k % n) = x;
    ++k;
  }
  return m;
}

void expect_reconstructs(const mcr::Matrix& a) {
  const mcr::Matrix l = mcr::cholesky(a);
  for (std::size_t i = 0; i < l.rows(); ++i)
    for (std::size_t j = i + 1; j < l.cols(); ++j) EXPECT_EQ(l(i, j), 0.0) << i << "," << j;
  for (std::size_t i = 0; i < l.rows(); ++i) EXPECT_GT(l(i, i), 0.0);

  const mcr::Matrix llt = mcr::multiply(l, mcr::transpose(l));
  for (std::size_t i = 0; i < a.rows(); ++i)
    for (std::size_t j = 0; j < a.cols(); ++j)
      EXPECT_NEAR(llt(i, j), a(i, j), 1e-12) << i << "," << j;
}

}  // namespace

TEST(Cholesky, OneByOne) {
  const mcr::Matrix l = mcr::cholesky(from_rows(1, {4.0}));
  EXPECT_EQ(l(0, 0), 2.0);
}

TEST(Cholesky, IdentityIsItsOwnFactor) {
  const mcr::Matrix l = mcr::cholesky(mcr::Matrix::identity(4));
  for (std::size_t i = 0; i < 4; ++i)
    for (std::size_t j = 0; j < 4; ++j) EXPECT_EQ(l(i, j), i == j ? 1.0 : 0.0);
}

TEST(Cholesky, TwoByTwoKnownFactor) {
  // [[1, r], [r, 1]] = L L^T with L = [[1, 0], [r, sqrt(1 - r^2)]].
  const double r = 0.6;
  const mcr::Matrix l = mcr::cholesky(from_rows(2, {1.0, r, r, 1.0}));
  EXPECT_EQ(l(1, 0), r);
  EXPECT_NEAR(l(1, 1), 0.8, 1e-15);
}

TEST(Cholesky, ReconstructsFiveAssetCorrelation) {
  expect_reconstructs(from_rows(5, {
                                       1.00, 0.60, 0.30, -0.20, 0.10,  //
                                       0.60, 1.00, 0.45, -0.10, 0.25,  //
                                       0.30, 0.45, 1.00, 0.05,  0.40,  //
                                       -0.20, -0.10, 0.05, 1.00, -0.30,  //
                                       0.10, 0.25, 0.40, -0.30, 1.00,
                                   }));
}

TEST(Cholesky, ReconstructsGeneralSpdMatrix) {
  // A covariance-like matrix with non-unit diagonal: B B^T + I is SPD.
  const mcr::Matrix b = from_rows(3, {2.0, -1.0, 0.5, 0.3, 1.5, -2.0, 1.0, 0.0, 0.7});
  mcr::Matrix a = mcr::multiply(b, mcr::transpose(b));
  for (std::size_t i = 0; i < 3; ++i) a(i, i) += 1.0;
  expect_reconstructs(a);
}

TEST(Cholesky, RejectsCorrelationAboveOne) {
  EXPECT_THROW((void)mcr::cholesky(from_rows(2, {1.0, 1.01, 1.01, 1.0})), std::invalid_argument);
}

TEST(Cholesky, RejectsRankDeficientMatrix) {
  // Perfectly correlated assets: positive semi-definite, not definite.
  EXPECT_THROW((void)mcr::cholesky(from_rows(3, {1, 1, 1, 1, 1, 1, 1, 1, 1})),
               std::invalid_argument);
}

TEST(Cholesky, RejectsIndefiniteMatrix) {
  // Pairwise correlations are each valid, jointly impossible.
  EXPECT_THROW(
      (void)mcr::cholesky(from_rows(3, {1.0, 0.9, -0.9, 0.9, 1.0, 0.9, -0.9, 0.9, 1.0})),
      std::invalid_argument);
}

TEST(Cholesky, RejectsAsymmetricAndNonSquare) {
  EXPECT_THROW((void)mcr::cholesky(from_rows(2, {1.0, 0.5, 0.4, 1.0})), std::invalid_argument);
  EXPECT_THROW((void)mcr::cholesky(mcr::Matrix(2, 3)), std::invalid_argument);
}

TEST(Cholesky, RejectsNaN) {
  EXPECT_THROW((void)mcr::cholesky(from_rows(1, {std::nan("")})), std::invalid_argument);
}
