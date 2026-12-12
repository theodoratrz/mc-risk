// Bounded tail memory: simulate_risk keeps only the values near or past the
// deepest VaR, and must give the same bits as a run that keeps every value.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

mcr::CorrelatedGbm three_assets() {
  mcr::Matrix rho(3, 3);
  const double r[3][3] = {{1.0, 0.5, -0.2}, {0.5, 1.0, 0.1}, {-0.2, 0.1, 1.0}};
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) rho(i, j) = r[i][j];
  return mcr::CorrelatedGbm({{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}, {250.0, 0.08, 0.15}}, rho,
                            10.0 / 252.0);
}

mcr::RiskOptions with_memory(mcr::RiskOptions opt, mcr::TailMemory mode) {
  opt.tail_memory = mode;
  return opt;
}

void expect_same_report(const mcr::RiskReport& a, const mcr::RiskReport& b,
                        const std::string& what) {
  EXPECT_EQ(a.pnl.count(), b.pnl.count()) << what;
  if (a.pnl.count() > 0) {
    EXPECT_TRUE(same_bits(a.pnl.mean(), b.pnl.mean())) << what;
    EXPECT_TRUE(same_bits(a.pnl.variance(), b.pnl.variance())) << what;
  }
  EXPECT_TRUE(same_bits(a.mean_std_error, b.mean_std_error)) << what;
  EXPECT_EQ(a.shift_components, b.shift_components) << what;
  ASSERT_EQ(a.tails.size(), b.tails.size()) << what;
  for (std::size_t k = 0; k < a.tails.size(); ++k) {
    EXPECT_EQ(a.tails[k].tail_size, b.tails[k].tail_size) << what << ", tail " << k;
    EXPECT_TRUE(same_bits(a.tails[k].var, b.tails[k].var)) << what << ", tail " << k;
    EXPECT_TRUE(same_bits(a.tails[k].cvar, b.tails[k].cvar)) << what << ", tail " << k;
  }
}

struct Case {
  const char* name;
  mcr::RiskOptions opt;
};

std::vector<Case> cases() {
  mcr::RiskOptions plain;
  mcr::RiskOptions anti;
  anti.antithetic = true;
  mcr::RiskOptions is;
  is.importance_sampling = true;
  mcr::RiskOptions mix = is;
  mix.shift_mixture = true;
  return {{"plain", plain}, {"antithetic", anti}, {"importance", is}, {"mixture", mix}};
}

}  // namespace

TEST(TailMemory, BoundedMatchesFullBitForBit) {
  // Sizes: the smallest that is bounded, and one over many chunks with a
  // partial last chunk (even, for antithetic pairs).
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double conf[] = {0.95, 0.999, 0.99};
  mcr::ThreadPool pool(4);
  for (const Case& c : cases()) {
    for (std::uint64_t n : {mcr::detail::kMinSampled, 30 * mcr::kPathsPerChunk + 778}) {
      const auto full = mcr::simulate_risk(model, pf, n, 51, conf, nullptr,
                                           with_memory(c.opt, mcr::TailMemory::full));
      EXPECT_EQ(full.tail_values_kept, n);
      for (mcr::ThreadPool* p : {static_cast<mcr::ThreadPool*>(nullptr), &pool}) {
        const auto bounded = mcr::simulate_risk(model, pf, n, 51, conf, p,
                                                with_memory(c.opt, mcr::TailMemory::bounded));
        const std::string what =
            std::string(c.name) + ", n=" + std::to_string(n) + (p ? ", pool" : ", no pool");
        expect_same_report(bounded, full, what);
        EXPECT_GT(bounded.tail_values_kept, 0u) << what;
        EXPECT_LT(bounded.tail_values_kept, n / 4) << what;
      }
    }
  }
}

TEST(TailMemory, KeepsAFewTimesTheTail) {
  // Plain: the pivot sits at 1.25x the deepest tail plus 64 sample values, so
  // about 7% of a million values for a 5% tail. Importance sampling keeps the
  // values inside each bracket, a few percent here.
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double conf[] = {0.95, 0.99};
  constexpr std::uint64_t kN = std::uint64_t{1} << 20;
  mcr::ThreadPool pool(4);
  mcr::RiskOptions opt;
  opt.tail_memory = mcr::TailMemory::bounded;
  const auto plain = mcr::simulate_risk(model, pf, kN, 52, conf, &pool, opt);
  EXPECT_GT(plain.tail_values_kept, kN / 20);
  EXPECT_LT(plain.tail_values_kept, kN / 12);
  opt.importance_sampling = true;
  const auto is = mcr::simulate_risk(model, pf, kN, 52, conf, &pool, opt);
  EXPECT_LT(is.tail_values_kept, kN / 4);
}

TEST(TailMemory, KeepsEverythingWhereBoundingDoesNotApply) {
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  mcr::RiskOptions opt;
  opt.tail_memory = mcr::TailMemory::bounded;
  const double deep[] = {0.99};
  const double wide[] = {0.7};  // tail over a quarter of the values
  constexpr std::uint64_t kN = mcr::detail::kMinSampled;
  EXPECT_EQ(mcr::simulate_risk(model, pf, kN - 2, 53, deep, nullptr, opt).tail_values_kept, kN - 2);
  EXPECT_EQ(mcr::simulate_risk(model, pf, kN, 53, wide, nullptr, opt).tail_values_kept, kN);
  const auto none = mcr::simulate_risk(model, pf, kN, 53, {}, nullptr, opt);
  EXPECT_EQ(none.tail_values_kept, kN);
  EXPECT_TRUE(none.tails.empty());
  // Importance sampling has no tail-size limit.
  opt.importance_sampling = true;
  EXPECT_LT(mcr::simulate_risk(model, pf, kN, 53, wide, nullptr, opt).tail_values_kept, kN);
}

TEST(TailMemory, AutomaticBoundsLargeRunsOnly) {
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double conf[] = {0.99};
  mcr::ThreadPool pool(4);
  constexpr std::uint64_t kFrom = mcr::kBoundedTailFrom;
  const auto below = mcr::simulate_risk(model, pf, kFrom - 1, 54, conf, &pool);
  EXPECT_EQ(below.tail_values_kept, kFrom - 1);
  const auto at = mcr::simulate_risk(model, pf, kFrom, 54, conf, &pool);
  EXPECT_LT(at.tail_values_kept, kFrom / 20);
  mcr::RiskOptions full;
  full.tail_memory = mcr::TailMemory::full;
  expect_same_report(at, mcr::simulate_risk(model, pf, kFrom, 54, conf, &pool, full), "automatic");
}

TEST(TailMemory, RejectsBadConfidencesBeforeSimulating) {
  const auto model = three_assets();
  const mcr::Portfolio pf{{10.0, -25.0, 3.0}};
  const double bad[] = {0.99, 1.0};
  mcr::RiskOptions opt;
  opt.tail_memory = mcr::TailMemory::bounded;
  EXPECT_THROW((void)mcr::simulate_risk(model, pf, 1 << 17, 55, bad, nullptr, opt),
               std::invalid_argument);
  opt.importance_sampling = true;
  EXPECT_THROW((void)mcr::simulate_risk(model, pf, 1 << 17, 55, bad, nullptr, opt),
               std::invalid_argument);
}
