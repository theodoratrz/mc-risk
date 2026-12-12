// Determinism across thread counts: every public entry point that takes a pool
// must give bit-identical results with no pool and with pools of any size.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/parallel.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

// No pool first, then pools of 1, 2, 3, 4 and 8 threads.
std::vector<std::unique_ptr<mcr::ThreadPool>> pools() {
  std::vector<std::unique_ptr<mcr::ThreadPool>> v;
  v.push_back(nullptr);
  for (std::size_t t : {1u, 2u, 3u, 4u, 8u}) v.push_back(std::make_unique<mcr::ThreadPool>(t));
  return v;
}

// Path counts around the chunk boundaries, plus one that spreads over many chunks.
constexpr std::uint64_t kSizes[] = {0,
                                    1,
                                    mcr::kPathsPerChunk - 1,
                                    mcr::kPathsPerChunk,
                                    mcr::kPathsPerChunk + 1,
                                    20 * mcr::kPathsPerChunk + 777};

mcr::CorrelatedGbm three_assets() {
  mcr::Matrix rho(3, 3);
  const double r[3][3] = {{1.0, 0.5, -0.2}, {0.5, 1.0, 0.1}, {-0.2, 0.1, 1.0}};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) rho(i, j) = r[i][j];
  return mcr::CorrelatedGbm({{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}, {250.0, 0.08, 0.15}}, rho,
                            10.0 / 252.0);
}

}  // namespace

TEST(Chunks, CoverThePathRangeInOrder) {
  for (std::uint64_t n : kSizes) {
    std::uint64_t expect_first = 0;
    for (std::uint64_t c = 0; c < mcr::chunk_count(n); ++c) {
      const auto r = mcr::chunk_range(c, n);
      ASSERT_EQ(r.first, expect_first) << n;
      ASSERT_GT(r.last, r.first) << n;
      ASSERT_LE(r.last - r.first, mcr::kPathsPerChunk) << n;
      expect_first = r.last;
    }
    EXPECT_EQ(expect_first, n);
  }
}

TEST(Determinism, PriceGbmIsBitIdenticalForAnyThreadCount) {
  const mcr::bs::Params p{100.0, 105.0, 0.03, 0.3, 0.5};
  for (std::uint64_t n : kSizes) {
    const auto ref = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, n, 11);
    EXPECT_EQ(ref.paths, n);
    for (auto& pool : pools()) {
      const auto r = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, n, 11, pool.get());
      const std::size_t threads = pool ? pool->size() : 0;
      EXPECT_EQ(r.paths, n) << threads << " threads, n=" << n;
      EXPECT_TRUE(same_bits(r.price, ref.price)) << threads << " threads, n=" << n;
      EXPECT_TRUE(same_bits(r.std_error, ref.std_error)) << threads << " threads, n=" << n;
    }
  }
}

TEST(Determinism, VarianceReductionIsBitIdenticalForAnyThreadCount) {
  const mcr::bs::Params p{100.0, 95.0, 0.02, 0.35, 0.75};
  for (const mcr::McOptions o : {mcr::McOptions{true, false}, mcr::McOptions{false, true},
                                 mcr::McOptions{true, true}}) {
    for (std::uint64_t n : {std::uint64_t{2}, 2 * mcr::kPathsPerChunk + 2, 20 * mcr::kPathsPerChunk + 778}) {
      const auto ref = mcr::price_gbm(p, mcr::PutPayoff{p.strike}, n, 13, nullptr, o);
      for (auto& pool : pools()) {
        const auto r = mcr::price_gbm(p, mcr::PutPayoff{p.strike}, n, 13, pool.get(), o);
        const std::size_t threads = pool ? pool->size() : 0;
        EXPECT_TRUE(same_bits(r.price, ref.price)) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.std_error, ref.std_error)) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.cv_beta, ref.cv_beta)) << threads << " threads, n=" << n;
      }
    }
  }
}

TEST(Determinism, PriceGbmIsStableAcrossRepeatedThreadedRuns) {
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.2, 1.0};
  mcr::ThreadPool pool(8);
  const auto ref = mcr::price_gbm(p, mcr::PutPayoff{p.strike}, 300'000, 3);
  for (int i = 0; i < 20; ++i) {
    const auto r = mcr::price_gbm(p, mcr::PutPayoff{p.strike}, 300'000, 3, &pool);
    ASSERT_TRUE(same_bits(r.price, ref.price)) << "run " << i;
    ASSERT_TRUE(same_bits(r.std_error, ref.std_error)) << "run " << i;
  }
}

TEST(Determinism, SimulatePnlIsBitIdenticalForAnyThreadCount) {
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  // A range that does not start at 0, so chunk offsets are exercised too.
  constexpr std::uint64_t kFirst = 12'345, kLast = kFirst + 5 * mcr::kPathsPerChunk + 99;
  std::vector<double> ref(kLast - kFirst);
  mcr::simulate_pnl(model, pf, 8, kFirst, kLast, ref);
  for (auto& pool : pools()) {
    std::vector<double> out(kLast - kFirst, -1.0);
    mcr::simulate_pnl(model, pf, 8, kFirst, kLast, out, pool.get());
    EXPECT_EQ(std::memcmp(out.data(), ref.data(), ref.size() * sizeof(double)), 0)
        << (pool ? pool->size() : 0) << " threads";
  }
}

TEST(Determinism, SimulateRiskIsBitIdenticalForAnyThreadCount) {
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double conf[] = {0.95, 0.99, 0.999};
  for (std::uint64_t n : {std::uint64_t{1}, mcr::kPathsPerChunk + 1, 20 * mcr::kPathsPerChunk + 777}) {
    const auto ref = mcr::simulate_risk(model, pf, n, 21, conf);
    for (auto& pool : pools()) {
      const auto r = mcr::simulate_risk(model, pf, n, 21, conf, pool.get());
      const std::size_t threads = pool ? pool->size() : 0;
      EXPECT_EQ(r.pnl.count(), n);
      EXPECT_TRUE(same_bits(r.pnl.mean(), ref.pnl.mean())) << threads << " threads, n=" << n;
      EXPECT_TRUE(same_bits(r.pnl.variance(), ref.pnl.variance())) << threads << " threads, n=" << n;
      ASSERT_EQ(r.tails.size(), ref.tails.size());
      for (std::size_t k = 0; k < ref.tails.size(); ++k) {
        EXPECT_EQ(r.tails[k].tail_size, ref.tails[k].tail_size);
        EXPECT_TRUE(same_bits(r.tails[k].var, ref.tails[k].var)) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.tails[k].cvar, ref.tails[k].cvar)) << threads << " threads, n=" << n;
      }
    }
  }
}

TEST(Determinism, AntitheticRiskIsBitIdenticalForAnyThreadCount) {
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double conf[] = {0.95, 0.99};
  for (std::uint64_t n : {std::uint64_t{2}, 2 * mcr::kPathsPerChunk + 2, 30 * mcr::kPathsPerChunk + 778}) {
    const auto ref = mcr::simulate_risk(model, pf, n, 31, conf, nullptr, {true});
    for (auto& pool : pools()) {
      const auto r = mcr::simulate_risk(model, pf, n, 31, conf, pool.get(), {true});
      const std::size_t threads = pool ? pool->size() : 0;
      EXPECT_TRUE(same_bits(r.pnl.mean(), ref.pnl.mean())) << threads << " threads, n=" << n;
      EXPECT_TRUE(same_bits(r.pnl.variance(), ref.pnl.variance())) << threads << " threads, n=" << n;
      EXPECT_TRUE(same_bits(r.mean_std_error, ref.mean_std_error)) << threads << " threads, n=" << n;
      for (std::size_t k = 0; k < ref.tails.size(); ++k) {
        EXPECT_TRUE(same_bits(r.tails[k].var, ref.tails[k].var)) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.tails[k].cvar, ref.tails[k].cvar)) << threads << " threads, n=" << n;
      }
    }
  }
}

TEST(Determinism, ChunkedMeanIsWithinRoundingOfSequentialMean) {
  // Chunking changes the rounding, not the estimator.
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.2, 1.0};
  constexpr std::uint64_t kPaths = 10 * mcr::kPathsPerChunk + 5;
  mcr::Moments seq;
  mcr::accumulate_gbm(p, mcr::CallPayoff{p.strike}, 9, 0, kPaths, seq);
  const auto chunked = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, kPaths, 9);
  EXPECT_NEAR(chunked.price, seq.mean(), 1e-12 * seq.mean());
  EXPECT_NEAR(chunked.std_error, seq.std_error(), 1e-9 * seq.std_error());
}

TEST(Determinism, PoolPropagatesInvalidInput) {
  const auto model = three_assets();
  const mcr::Portfolio wrong_size{{1.0, 2.0}};
  mcr::ThreadPool pool(4);
  const double conf[] = {0.99};
  EXPECT_THROW((void)mcr::simulate_risk(model, wrong_size, 100'000, 1, conf, &pool),
               std::invalid_argument);
  // Still usable afterwards.
  const mcr::Portfolio pf{{1.0, 1.0, 1.0}};
  EXPECT_EQ(mcr::simulate_risk(model, pf, 100'000, 1, conf, &pool).pnl.count(), 100'000u);
}

TEST(Determinism, ImportanceSampledRiskIsBitIdenticalForAnyThreadCount) {
  // Sizes cover the whole-sample path (n below 4 chunks) and the bracketed one.
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double conf[] = {0.95, 0.99, 0.999};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  for (std::uint64_t n : {std::uint64_t{1}, 2 * mcr::kPathsPerChunk + 3, 30 * mcr::kPathsPerChunk + 777}) {
    const auto ref = mcr::simulate_risk(model, pf, n, 41, conf, nullptr, opt);
    for (auto& pool : pools()) {
      const auto r = mcr::simulate_risk(model, pf, n, 41, conf, pool.get(), opt);
      const std::size_t threads = pool ? pool->size() : 0;
      for (std::size_t k = 0; k < ref.tails.size(); ++k) {
        EXPECT_EQ(r.tails[k].tail_size, ref.tails[k].tail_size) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.tails[k].var, ref.tails[k].var)) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.tails[k].cvar, ref.tails[k].cvar)) << threads << " threads, n=" << n;
      }
    }
  }
}

TEST(Determinism, ShiftMixtureRiskIsBitIdenticalForAnyThreadCount) {
  // Three similar short positions on uncorrelated assets over a year: losses
  // come from any one of them, so the mixture has several components.
  const mcr::CorrelatedGbm model({{100.0, 0.05, 0.6}, {90.0, 0.04, 0.6}, {110.0, 0.05, 0.55}},
                                 mcr::Matrix::identity(3), 1.0);
  const mcr::Portfolio pf{{-1.0, -1.1, -0.9}};
  const double conf[] = {0.99, 0.999};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  opt.shift_mixture = true;
  for (std::uint64_t n : {std::uint64_t{100}, 30 * mcr::kPathsPerChunk + 777}) {
    const auto ref = mcr::simulate_risk(model, pf, n, 43, conf, nullptr, opt);
    EXPECT_GT(ref.shift_components, 2u);
    for (auto& pool : pools()) {
      const auto r = mcr::simulate_risk(model, pf, n, 43, conf, pool.get(), opt);
      const std::size_t threads = pool ? pool->size() : 0;
      EXPECT_EQ(r.shift_components, ref.shift_components);
      for (std::size_t k = 0; k < ref.tails.size(); ++k) {
        EXPECT_TRUE(same_bits(r.tails[k].var, ref.tails[k].var)) << threads << " threads, n=" << n;
        EXPECT_TRUE(same_bits(r.tails[k].cvar, ref.tails[k].cvar)) << threads << " threads, n=" << n;
      }
    }
  }
}
