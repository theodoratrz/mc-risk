// The OpenMP backend of ThreadPool: same task semantics as the std::thread
// backend, and bit-identical results. In a build without MCR_OPENMP only the
// error for asking for it is tested.
#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mcr/gbm.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

using Backend = mcr::ThreadPool::Backend;

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

#define MCR_REQUIRE_OPENMP()                                         \
  if (!mcr::ThreadPool::openmp_available()) GTEST_SKIP() << "built without MCR_OPENMP"

mcr::CorrelatedGbm four_assets() {
  mcr::Matrix rho(4, 4);
  for (std::size_t i = 0; i < 4; ++i)
    for (std::size_t j = 0; j < 4; ++j) rho(i, j) = i == j ? 1.0 : 0.35;
  return {{{100.0, 0.05, 0.2}, {50.0, 0.03, 0.35}, {80.0, 0.0, 0.25}, {120.0, 0.07, 0.15}},
          rho,
          10.0 / 252.0};
}

}  // namespace

TEST(OpenMpBackend, ThrowsAClearErrorWhenNotBuilt) {
  if (mcr::ThreadPool::openmp_available()) {
    EXPECT_NO_THROW(mcr::ThreadPool(2, Backend::openmp));
    return;
  }
  try {
    mcr::ThreadPool pool(2, Backend::openmp);
    FAIL() << "expected std::invalid_argument";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("MCR_OPENMP"), std::string::npos) << e.what();
  }
}

TEST(OpenMpBackend, RunsEveryTaskExactlyOnce) {
  MCR_REQUIRE_OPENMP();
  for (std::size_t threads : {1u, 2u, 3u, 8u}) {
    mcr::ThreadPool pool(threads, Backend::openmp);
    EXPECT_EQ(pool.size(), threads);
    EXPECT_EQ(pool.backend(), Backend::openmp);
    for (std::size_t n : {0u, 1u, 2u, 7u, 9u, 1000u, 100'003u}) {
      std::vector<std::atomic<int>> hits(n);
      pool.parallel_for(n, [&](std::size_t i) { hits[i].fetch_add(1, std::memory_order_relaxed); });
      for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(hits[i].load(), 1) << threads << " " << n;
    }
  }
}

TEST(OpenMpBackend, UsesAtMostItsOwnThreadCountWhatEverTheOtherPools) {
  // num_threads is set per region: a pool of 2 and a pool of 6 used in turn
  // keep their own sizes.
  MCR_REQUIRE_OPENMP();
  mcr::ThreadPool small(2, Backend::openmp), big(6, Backend::openmp);
  for (int round = 0; round < 3; ++round)
    for (auto* pool : {&small, &big}) {
      std::mutex m;
      std::set<std::thread::id> ids;
      pool->parallel_for(2000, [&](std::size_t) {
        volatile double x = 0.0;
        for (int k = 0; k < 2000; ++k) x = x + 1.0;
        const std::lock_guard lk(m);
        ids.insert(std::this_thread::get_id());
      });
      EXPECT_LE(ids.size(), pool->size());
      EXPECT_GE(ids.size(), 1u);
    }
}

TEST(OpenMpBackend, RethrowsTheFirstExceptionAndStaysUsable) {
  MCR_REQUIRE_OPENMP();
  mcr::ThreadPool pool(4, Backend::openmp);
  EXPECT_THROW(pool.parallel_for(1000,
                                 [](std::size_t i) {
                                   if (i % 97 == 13) throw std::runtime_error("task failed");
                                 }),
               std::runtime_error);
  std::atomic<std::size_t> count{0};
  pool.parallel_for(100, [&](std::size_t) { count.fetch_add(1); });
  EXPECT_EQ(count.load(), 100u);
}

TEST(OpenMpBackend, NestedCallsRunInlineOnTheCallingThread) {
  MCR_REQUIRE_OPENMP();
  mcr::ThreadPool outer(4, Backend::openmp), inner_omp(4, Backend::openmp), inner_threads(4);
  std::atomic<int> wrong_thread{0}, total{0};
  outer.parallel_for(16, [&](std::size_t) {
    const auto me = std::this_thread::get_id();
    for (auto* inner : {&inner_omp, &inner_threads})
      inner->parallel_for(8, [&](std::size_t) {
        if (std::this_thread::get_id() != me) wrong_thread.fetch_add(1);
        total.fetch_add(1);
      });
  });
  EXPECT_EQ(wrong_thread.load(), 0);
  EXPECT_EQ(total.load(), 16 * 16);
  // And an OpenMP pool nested inside a std::thread pool.
  inner_threads.parallel_for(8, [&](std::size_t) {
    const auto me = std::this_thread::get_id();
    inner_omp.parallel_for(8, [&](std::size_t) {
      if (std::this_thread::get_id() != me) wrong_thread.fetch_add(1);
    });
  });
  EXPECT_EQ(wrong_thread.load(), 0);
}

TEST(OpenMpBackend, PricerIsBitIdenticalToTheThreadPool) {
  MCR_REQUIRE_OPENMP();
  const mcr::bs::Params p{100.0, 105.0, 0.03, 0.25, 1.0};
  constexpr std::uint64_t n = 5 * mcr::kPathsPerChunk + 124;  // even, for antithetic pairs
  for (const mcr::McOptions opt : {mcr::McOptions{}, mcr::McOptions{true, true}}) {
    const auto serial = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, n, 42, nullptr, opt);
    for (std::size_t threads : {1u, 2u, 3u, 4u, 8u}) {
      mcr::ThreadPool pool(threads), omp(threads, Backend::openmp);
      const auto a = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, n, 42, &pool, opt);
      const auto b = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, n, 42, &omp, opt);
      EXPECT_TRUE(same_bits(a.price, b.price)) << threads;
      EXPECT_TRUE(same_bits(a.std_error, b.std_error)) << threads;
      EXPECT_TRUE(same_bits(serial.price, b.price)) << threads;
    }
  }
}

TEST(OpenMpBackend, VarRunIsBitIdenticalToTheThreadPool) {
  MCR_REQUIRE_OPENMP();
  const auto model = four_assets();
  const mcr::Portfolio pf{{100.0, -40.0, 60.0, 30.0}};
  const double conf[] = {0.99, 0.999};
  constexpr std::uint64_t n = 7 * mcr::kPathsPerChunk + 5;
  for (bool is : {false, true}) {
    mcr::RiskOptions opt;
    opt.importance_sampling = is;
    const auto serial = mcr::simulate_risk(model, pf, n, 9, conf, nullptr, opt);
    for (std::size_t threads : {1u, 2u, 3u, 4u, 8u}) {
      mcr::ThreadPool pool(threads), omp(threads, Backend::openmp);
      const auto a = mcr::simulate_risk(model, pf, n, 9, conf, &pool, opt);
      const auto b = mcr::simulate_risk(model, pf, n, 9, conf, &omp, opt);
      for (std::size_t k = 0; k < 2; ++k) {
        EXPECT_TRUE(same_bits(a.tails[k].var, b.tails[k].var)) << threads << " " << is;
        EXPECT_TRUE(same_bits(a.tails[k].cvar, b.tails[k].cvar)) << threads << " " << is;
        EXPECT_TRUE(same_bits(serial.tails[k].var, b.tails[k].var)) << threads << " " << is;
      }
      EXPECT_TRUE(same_bits(a.pnl.mean(), b.pnl.mean()) ||
                  (std::isnan(a.pnl.mean()) && std::isnan(b.pnl.mean())));
      EXPECT_TRUE(same_bits(a.pnl.variance(), b.pnl.variance()));
    }
  }
}
