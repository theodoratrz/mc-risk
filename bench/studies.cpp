// Replication studies behind the README's accuracy figures. Each study prints
// raw per-run results as CSV on stdout (one row per independent run); the
// ratios and figures are computed from these rows by docs/plots/make_plots.py,
// so nothing in a figure is typed in by hand.
//
//   mcr_studies importance   > bench/results/<machine>-study-importance.csv
//   mcr_studies antithetic   > bench/results/<machine>-study-antithetic.csv
//   mcr_studies mixture      > bench/results/<machine>-study-mixture.csv
//   mcr_studies covariance   > bench/results/<machine>-study-covariance.csv
//
// Every run has a fixed seed, so a study reproduces bit for bit on any machine
// with the same FMA setting. The thread pool only changes the speed.

#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/returns.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace {

struct Book {
  std::string name;
  mcr::CorrelatedGbm model;
  mcr::Portfolio pf;
};

constexpr std::size_t kRuns = 200;
constexpr std::uint64_t kPaths = 20'000;

void row(const char* study, const std::string& book, double conf, const char* method,
         std::size_t run,
         const mcr::RiskReport& r) {
  std::printf("%s,%s,%.6g,%s,%zu,%.17g,%.17g,%zu\n", study, book.c_str(), conf, method, run,
              r.tails[0].var, r.tails[0].cvar, r.shift_components);
}

// The runs of one study cell, spread over the pool one run per task (a run of
// 20k paths is about one chunk, so the pool would idle inside it). Each run is
// a pure function of its seed, so the rows are the same bits however they are
// scheduled.
template <class F>
std::vector<mcr::RiskReport> runs(mcr::ThreadPool& pool, F&& run) {
  std::vector<mcr::RiskReport> out(kRuns);
  pool.parallel_for(kRuns, [&](std::size_t k) { out[k] = run(k); });
  return out;
}

void header() { std::printf("study,book,confidence,method,run,var,cvar,components\n"); }

// Long 100 units of one asset (vol 30%), and a 10-asset long/short book (long 7,
// short 3, vols 15% to 42%, correlation 0.3); both over 10 days.
std::vector<Book> importance_books() {
  const double h = 10.0 / 252.0;
  std::vector<Book> books;
  books.push_back({"1 asset", mcr::CorrelatedGbm({{100.0, 0.08, 0.30}}, mcr::Matrix::identity(1), h),
                   mcr::Portfolio{{100.0}}});
  constexpr std::size_t n = 10;
  std::vector<mcr::Asset> assets;
  mcr::Matrix rho(n, n);
  mcr::Portfolio pf;
  for (std::size_t i = 0; i < n; ++i) {
    const auto d = static_cast<double>(i);
    assets.push_back({50.0 + 10.0 * d, 0.02 + 0.01 * d, 0.15 + 0.03 * d});
    for (std::size_t j = 0; j < n; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
    pf.quantity.push_back(i % 3 == 2 ? -80.0 : 100.0);
  }
  books.push_back({"10 assets", mcr::CorrelatedGbm(std::move(assets), rho, h), pf});
  return books;
}

// One-year books: short baskets of uncorrelated assets (vol 60%, one unit short
// each), a pair trade (long one, short another, correlation 0.9, vol 40%) and a
// long basket for contrast.
std::vector<Book> mixture_books() {
  std::vector<Book> books;
  const auto basket = [&](std::size_t n, double q) {
    return Book{(q < 0 ? "short " : "long ") + std::to_string(n),
                mcr::CorrelatedGbm(std::vector<mcr::Asset>(n, {100.0, 0.05, 0.6}),
                                   mcr::Matrix::identity(n), 1.0),
                mcr::Portfolio{std::vector<double>(n, q)}};
  };
  for (std::size_t n : {std::size_t{2}, std::size_t{4}, std::size_t{10}, std::size_t{50}}) books.push_back(basket(n, -1.0));
  mcr::Matrix rho(2, 2);
  rho(0, 0) = rho(1, 1) = 1.0;
  rho(0, 1) = rho(1, 0) = 0.9;
  books.push_back({"pair", mcr::CorrelatedGbm({{100.0, 0.05, 0.4}, {100.0, 0.05, 0.4}}, rho, 1.0),
                   mcr::Portfolio{{1.0, -1.0}}});
  books.push_back(basket(4, 1.0));
  return books;
}

// Antithetic pairs against plain sampling: 400 runs of 20k P&L values each,
// the P&L mean and 99% VaR and CVaR per run. Short-horizon books are nearly
// linear in z, where the pair cancels most of the mean's error; a one-year,
// 60%-vol asset is not.
int antithetic(mcr::ThreadPool& pool) {
  std::printf("study,book,method,run,mean,var,cvar\n");
  constexpr std::size_t kAntiRuns = 400;
  const double h = 10.0 / 252.0;
  const auto equicorrelated = [&](std::size_t n) {
    std::vector<mcr::Asset> assets;
    mcr::Matrix rho(n, n);
    for (std::size_t i = 0; i < n; ++i) {
      assets.push_back({100.0 + static_cast<double>(i), 0.05, 0.2 + 0.01 * static_cast<double>(i % 10)});
      for (std::size_t j = 0; j < n; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
    }
    return Book{std::to_string(n) + (n == 1 ? " asset 10 days" : " assets 10 days"),
                mcr::CorrelatedGbm(std::move(assets), rho, h),
                mcr::Portfolio{std::vector<double>(n, 1.0)}};
  };
  std::vector<Book> books{equicorrelated(1), equicorrelated(10)};
  books.push_back({"1 asset 1 year vol 60%",
                   mcr::CorrelatedGbm({{100.0, 0.05, 0.6}}, mcr::Matrix::identity(1), 1.0),
                   mcr::Portfolio{{1.0}}});
  const double conf[] = {0.99};
  for (const auto& b : books)
    for (int anti = 0; anti < 2; ++anti) {
      std::vector<mcr::RiskReport> rs(kAntiRuns);
      pool.parallel_for(kAntiRuns, [&](std::size_t k) {
        rs[k] = mcr::simulate_risk(b.model, b.pf, kPaths, 5000 + k, conf, nullptr,
                                   mcr::RiskOptions{anti == 1});
      });
      for (std::size_t k = 0; k < kAntiRuns; ++k)
        std::printf("antithetic,%s,%s,%zu,%.17g,%.17g,%.17g\n", b.name.c_str(),
                    anti ? "antithetic" : "plain", k, rs[k].pnl.mean(), rs[k].tails[0].var,
                    rs[k].tails[0].cvar);
    }
  return 0;
}

int importance(mcr::ThreadPool& pool) {
  header();
  for (const auto& b : importance_books())
    for (double c : {0.95, 0.99, 0.999, 0.9999}) {
      const double conf[] = {c};
      for (int is = 0; is < 2; ++is) {
        mcr::RiskOptions opt;
        opt.importance_sampling = is == 1;
        const auto rs = runs(pool, [&](std::size_t k) {
          return mcr::simulate_risk(b.model, b.pf, kPaths, 1000 + k, conf, nullptr, opt);
        });
        for (std::size_t k = 0; k < kRuns; ++k)
          row("importance", b.name, c, is ? "importance" : "plain", k,
              rs[k]);
      }
    }
  return 0;
}

int mixture(mcr::ThreadPool& pool) {
  header();
  const char* methods[] = {"plain", "single", "mixture"};
  for (const auto& b : mixture_books())
    for (double c : {0.99, 0.999}) {
      const double conf[] = {c};
      for (int m = 0; m < 3; ++m) {
        mcr::RiskOptions opt;
        opt.importance_sampling = m > 0;
        opt.shift_mixture = m == 2;
        const auto rs = runs(pool, [&](std::size_t k) {
          return mcr::simulate_risk(b.model, b.pf, kPaths, 1000 + k, conf, nullptr, opt);
        });
        for (std::size_t k = 0; k < kRuns; ++k)
          row("mixture", b.name, c, methods[m], k, rs[k]);
      }
    }
  return 0;
}

// Covariance recovery: synthetic daily returns of five assets with a known
// covariance, the sample covariance's relative Frobenius error and the largest
// correlation and vol errors, for 50 independent series at each length.
int covariance(mcr::ThreadPool& pool) {
  std::printf("study,observations,run,frobenius_rel,max_corr_abs,max_vol_rel,expected_frobenius_rel\n");
  const std::vector<double> mean{0.0004, -0.0002, 0.0, 0.0003, 0.0001};
  const std::vector<double> vols{0.01, 0.015, 0.02, 0.025, 0.03};
  const double r[5][5] = {{1.0, 0.7, 0.3, -0.2, 0.1},
                          {0.7, 1.0, 0.4, -0.1, 0.2},
                          {0.3, 0.4, 1.0, 0.0, 0.5},
                          {-0.2, -0.1, 0.0, 1.0, 0.3},
                          {0.1, 0.2, 0.5, 0.3, 1.0}};
  mcr::Matrix corr(5, 5);
  for (std::size_t i = 0; i < 5; ++i)
    for (std::size_t j = 0; j < 5; ++j) corr(i, j) = r[i][j];
  const auto cov = mcr::covariance_from(vols, corr);
  double norm2 = 0.0, k2 = 0.0;
  for (std::size_t i = 0; i < 5; ++i)
    for (std::size_t j = 0; j < 5; ++j) {
      norm2 += cov(i, j) * cov(i, j);
      k2 += cov(i, j) * cov(i, j) + cov(i, i) * cov(j, j);
    }
  std::uint64_t seed = 1;
  for (std::uint64_t t : {100ull, 300ull, 1'000ull, 3'000ull, 10'000ull, 30'000ull, 100'000ull,
                          300'000ull, 1'000'000ull})
    for (int k = 0; k < 50; ++k, ++seed) {
      const auto est = mcr::estimate_covariance(mcr::synthetic_returns(mean, cov, t, seed, &pool),
                                                &pool);
      const auto s = est.covariance();
      const auto c = mcr::correlation_from_covariance(s);
      double d2 = 0.0, max_corr = 0.0, max_vol = 0.0;
      for (std::size_t i = 0; i < 5; ++i) {
        max_vol = std::max(max_vol, std::abs(std::sqrt(s(i, i)) / vols[i] - 1.0));
        for (std::size_t j = 0; j < 5; ++j) {
          d2 += (s(i, j) - cov(i, j)) * (s(i, j) - cov(i, j));
          max_corr = std::max(max_corr, std::abs(c(i, j) - corr(i, j)));
        }
      }
      std::printf("covariance,%llu,%d,%.17g,%.17g,%.17g,%.17g\n", static_cast<unsigned long long>(t),
                  k, std::sqrt(d2 / norm2), max_corr, max_vol,
                  std::sqrt(k2 / norm2 / static_cast<double>(t - 1)));
    }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string which = argc == 2 ? argv[1] : "";
  mcr::ThreadPool pool(0);
  if (which == "importance") return importance(pool);
  if (which == "mixture") return mixture(pool);
  if (which == "antithetic") return antithetic(pool);
  if (which == "covariance") return covariance(pool);
  std::fprintf(stderr, "usage: %s importance|mixture|antithetic|covariance\n",
               argv[0]);
  return 2;
}
