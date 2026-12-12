// The CUDA backend's kernels and driver (mcr/gpu_engine.hpp), run on the CPU
// through HostExec: every path, every shard and every merged report must have
// the CPU engine's bits. This checks everything the GPU runs except the CUDA
// runtime calls (tests/cuda/test_cuda.cpp does those, on a GPU).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/cuda.hpp"
#include "mcr/gpu_engine.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

namespace engine = mcr::cuda::engine;
namespace gpu = mcr::cuda::detail;
using mcr::OptionKind;

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

struct Book {
  std::string name;
  mcr::CorrelatedGbm model;
  mcr::Portfolio pf;
};

mcr::CorrelatedGbm equicorrelated(std::size_t n, double rho, double horizon) {
  std::vector<mcr::Asset> assets;
  mcr::Matrix c(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    assets.push_back({50.0 + 10.0 * static_cast<double>(i), 0.02 + 0.005 * static_cast<double>(i),
                      0.15 + 0.03 * static_cast<double>(i % 7)});
    for (std::size_t j = 0; j < n; ++j) c(i, j) = i == j ? 1.0 : rho;
  }
  return {std::move(assets), c, horizon};
}

Book options_book() {
  auto model = equicorrelated(3, 0.4, 10.0 / 252.0);
  const double h = model.horizon();
  mcr::Portfolio pf{{10.0, 0.0, -3.0},
                    {{0, OptionKind::call, 50.0, 0.25, -40.0},
                     {0, OptionKind::put, 50.0, 0.25, -50.0},
                     {1, OptionKind::put, 60.0, h, 30.0},
                     {2, OptionKind::call, 75.0, 1.0, 20.0}},
                    0.03};
  return {"options", std::move(model), std::move(pf)};
}

// Odd and even asset counts, long/short books, and options of both kinds.
std::vector<Book> books() {
  std::vector<Book> out;
  for (std::size_t n : {1u, 2u, 5u, 8u}) {
    auto model = equicorrelated(n, 0.3, 10.0 / 252.0);
    mcr::Portfolio pf;
    for (std::size_t i = 0; i < n; ++i) pf.quantity.push_back(i % 3 == 2 ? -80.0 : 100.0);
    out.push_back({std::to_string(n) + " assets", std::move(model), std::move(pf)});
  }
  out.push_back(options_book());
  return out;
}

Book short_basket() {
  return {"short basket",
          mcr::CorrelatedGbm(std::vector<mcr::Asset>(4, {100.0, 0.05, 0.6}),
                             mcr::Matrix::identity(4), 1.0),
          mcr::Portfolio{{-1.0, -1.0, -1.0, -1.0}}};
}

constexpr std::uint64_t kFirst = 1000;
constexpr std::uint64_t kLast = kFirst + 2 * mcr::kPathsPerChunk + 77;

void expect_same_moments(const std::vector<mcr::Moments>& a, const std::vector<mcr::Moments>& b,
                         const std::string& what) {
  ASSERT_EQ(a.size(), b.size()) << what;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].count(), b[i].count()) << what << " chunk " << i;
    EXPECT_TRUE(same_bits(a[i].mean(), b[i].mean())) << what << " chunk " << i;
    EXPECT_TRUE(same_bits(a[i].m2(), b[i].m2())) << what << " chunk " << i;
  }
}

void expect_same_shard(const mcr::RiskShard& got, const mcr::RiskShard& want,
                       const std::string& what) {
  EXPECT_EQ(got.chunks.first, want.chunks.first) << what;
  EXPECT_EQ(got.chunks.last, want.chunks.last) << what;
  expect_same_moments(got.values, want.values, what + " values");
  expect_same_moments(got.pair_means, want.pair_means, what + " pair means");
  EXPECT_TRUE(same(got.kept, want.kept))
      << what << ": " << got.kept.size() << " kept vs " << want.kept.size();
  ASSERT_EQ(got.below.size(), want.below.size()) << what;
  for (std::size_t k = 0; k < got.below.size(); ++k) {
    ASSERT_EQ(got.below[k].size(), want.below[k].size()) << what;
    for (std::size_t j = 0; j < got.below[k].size(); ++j) {
      EXPECT_TRUE(same_bits(got.below[k][j].w, want.below[k][j].w)) << what << " " << k << " " << j;
      EXPECT_TRUE(same_bits(got.below[k][j].wx, want.below[k][j].wx)) << what << " " << k << " " << j;
      EXPECT_EQ(got.below[k][j].count, want.below[k][j].count) << what << " " << k << " " << j;
    }
  }
  ASSERT_EQ(got.inside.size(), want.inside.size()) << what;
  for (std::size_t k = 0; k < got.inside.size(); ++k) {
    ASSERT_EQ(got.inside[k].size(), want.inside[k].size()) << what << " confidence " << k;
    for (std::size_t i = 0; i < got.inside[k].size(); ++i) {
      ASSERT_TRUE(same_bits(got.inside[k][i].x, want.inside[k][i].x)) << what << " " << k << " " << i;
      ASSERT_TRUE(same_bits(got.inside[k][i].w, want.inside[k][i].w)) << what << " " << k << " " << i;
    }
  }
}

void expect_same_report(const mcr::RiskReport& got, const mcr::RiskReport& want,
                        const std::string& what) {
  EXPECT_EQ(got.pnl.count(), want.pnl.count()) << what;
  EXPECT_TRUE(same_bits(got.pnl.mean(), want.pnl.mean())) << what;
  EXPECT_TRUE(same_bits(got.pnl.variance(), want.pnl.variance())) << what;
  EXPECT_TRUE(same_bits(got.mean_std_error, want.mean_std_error)) << what;
  ASSERT_EQ(got.tails.size(), want.tails.size()) << what;
  for (std::size_t k = 0; k < got.tails.size(); ++k) {
    EXPECT_EQ(got.tails[k].tail_size, want.tails[k].tail_size) << what << " tail " << k;
    EXPECT_TRUE(same_bits(got.tails[k].var, want.tails[k].var)) << what << " tail " << k;
    EXPECT_TRUE(same_bits(got.tails[k].cvar, want.tails[k].cvar)) << what << " tail " << k;
  }
}

mcr::RiskShard host_shard(const Book& b, const mcr::RiskPlan& plan, mcr::ChunkRange range,
                          std::uint64_t slab) {
  engine::HostExec ex;
  mcr::cuda::GpuOptions opt;
  opt.slab_chunks = slab;
  const gpu::Shifts shifts = plan.importance_sampling ? gpu::make_shifts(plan.mix) : gpu::Shifts{};
  return engine::run_shard(ex, gpu::make_book(b.model, b.pf), shifts, plan, range, opt,
                           mcr::math::kFusedMulAdd);
}

struct RiskRun {
  std::string name;
  Book book;
  mcr::RiskOptions opt;
};

std::vector<RiskRun> runs() {
  std::vector<RiskRun> out;
  const Book five = books()[2];
  out.push_back({"plain", five, {}});
  out.push_back({"antithetic", five, {}});
  out.back().opt.antithetic = true;
  out.push_back({"importance", five, {}});
  out.back().opt.importance_sampling = true;
  out.push_back({"mixture", short_basket(), {}});
  out.back().opt.importance_sampling = true;
  out.back().opt.shift_mixture = true;
  out.push_back({"options", options_book(), {}});
  out.push_back({"options mixture", options_book(), {}});
  out.back().opt.importance_sampling = true;
  out.back().opt.shift_mixture = true;
  return out;
}

}  // namespace

TEST(GpuEngine, PathsMatchTheCpuBitForBit) {
  for (const Book& b : books()) {
    const gpu::Book book = gpu::make_book(b.model, b.pf);
    for (std::uint64_t slab : {std::uint64_t{1}, std::uint64_t{256}}) {
      engine::HostExec ex;
      mcr::cuda::GpuOptions opt;
      opt.slab_chunks = slab;
      std::vector<double> want(kLast - kFirst), got(kLast - kFirst);
      mcr::simulate_pnl(b.model, b.pf, 42, kFirst, kLast, want);
      engine::simulate(ex, book, {}, gpu::Kind::plain, 42, kFirst, kLast, got.data(), nullptr,
                       opt, mcr::math::kFusedMulAdd);
      EXPECT_TRUE(same(got, want)) << b.name << ", slab " << slab;

      std::vector<double> want2(2 * (kLast - kFirst)), got2(want2.size());
      mcr::simulate_pnl_antithetic(b.model, b.pf, 43, kFirst, kLast, want2);
      engine::simulate(ex, book, {}, gpu::Kind::antithetic, 43, kFirst, kLast, got2.data(),
                       nullptr, opt, mcr::math::kFusedMulAdd);
      EXPECT_TRUE(same(got2, want2)) << b.name << " antithetic, slab " << slab;
    }
  }
}

TEST(GpuEngine, ShiftedPathsAndWeightsMatchTheCpuBitForBit) {
  std::vector<Book> all = books();
  all.push_back(short_basket());
  for (const Book& b : all) {
    const mcr::ShiftMixture single({mcr::loss_shift(b.model, b.pf, 3.0)}, {1.0});
    const mcr::ShiftMixture fitted = mcr::fit_shift_mixture(b.model, b.pf, 0.999, 7);
    for (const mcr::ShiftMixture* mix : {&single, &fitted}) {
      const std::string what =
          b.name + (mix == &single ? ", one shift" : ", mixture of " + std::to_string(mix->size()));
      std::vector<double> cx(kLast - kFirst), cw(cx.size()), gx(cx.size()), gw(cx.size());
      mcr::simulate_pnl_shifted(b.model, b.pf, *mix, 44, kFirst, kLast, cx, cw);
      engine::HostExec ex;
      engine::simulate(ex, gpu::make_book(b.model, b.pf), gpu::make_shifts(*mix),
                       gpu::Kind::shifted, 44, kFirst, kLast, gx.data(), gw.data(), {},
                       mcr::math::kFusedMulAdd);
      EXPECT_TRUE(same(gx, cx)) << what << " P&L";
      EXPECT_TRUE(same(gw, cw)) << what << " weights";
    }
  }
}

TEST(GpuEngine, ShardsMatchTheCpuBitForBit) {
  mcr::ThreadPool pool(4);
  const double conf[] = {0.95, 0.999, 0.99};
  for (const RiskRun& r : runs()) {
    // Below the sample (pivot +inf, brackets everything) and above it.
    for (std::uint64_t n : {std::uint64_t{50'001}, std::uint64_t{200'001}}) {
      const std::uint64_t paths = r.opt.antithetic ? n + 1 : n;
      const mcr::RiskPlan plan =
          mcr::plan_risk(r.book.model, r.book.pf, paths, 9, conf, &pool, r.opt);
      const mcr::ChunkRange ranges[] = {{0, plan.chunks}, {1, plan.chunks / 2 + 1}, {2, 2}};
      for (const mcr::ChunkRange range : ranges)
        for (std::uint64_t slab : {std::uint64_t{1}, std::uint64_t{3}, std::uint64_t{256}})
          expect_same_shard(host_shard(r.book, plan, range, slab),
                            mcr::run_risk_shard(r.book.model, r.book.pf, plan, range, &pool),
                            r.name + ", " + std::to_string(paths) + " paths, chunks [" +
                                std::to_string(range.first) + ", " + std::to_string(range.last) +
                                "), slab " + std::to_string(slab));
    }
  }
}

TEST(GpuEngine, MergedShardsGiveTheSimulateRiskReport) {
  mcr::ThreadPool pool(4);
  const double conf[] = {0.99, 0.999};
  for (const RiskRun& r : runs()) {
    const mcr::RiskPlan plan =
        mcr::plan_risk(r.book.model, r.book.pf, 300'000, 13, conf, &pool, r.opt);
    // Half the shards from the GPU code, half from the CPU.
    std::vector<mcr::RiskShard> shards;
    for (std::uint64_t i = 0; i < 4; ++i) {
      const mcr::ChunkRange range = mcr::shard_chunks(plan, i, 4);
      shards.push_back(i % 2 == 0 ? host_shard(r.book, plan, range, 2)
                                  : mcr::run_risk_shard(r.book.model, r.book.pf, plan, range));
    }
    const mcr::RiskMerge merged = mcr::merge_risk_shards(plan, std::move(shards));
    ASSERT_TRUE(merged.missed.empty()) << r.name;
    expect_same_report(merged.report,
                       mcr::simulate_risk(r.book.model, r.book.pf, 300'000, 13, conf, &pool,
                                          r.opt),
                       r.name);
  }
}

TEST(GpuEngine, RejectsWhatTheGpuCannotRun) {
  engine::HostExec ex;
  const Book b = books()[0];
  const gpu::Book book = gpu::make_book(b.model, b.pf);
  std::vector<double> out(10);
  mcr::cuda::GpuOptions opt;
  // A build that rounds multiply-adds the other way.
  EXPECT_THROW(engine::simulate(ex, book, {}, gpu::Kind::plain, 1, 0, 10, out.data(), nullptr,
                                opt, !mcr::math::kFusedMulAdd),
               std::runtime_error);
  opt.slab_chunks = 0;
  EXPECT_THROW(engine::simulate(ex, book, {}, gpu::Kind::plain, 1, 0, 10, out.data(), nullptr,
                                opt, mcr::math::kFusedMulAdd),
               std::invalid_argument);
  EXPECT_THROW(engine::simulate(ex, book, {}, gpu::Kind::shifted, 1, 0, 10, out.data(),
                                out.data(), {}, mcr::math::kFusedMulAdd),
               std::invalid_argument);  // no shift components
  const auto big = equicorrelated(mcr::cuda::kMaxAssets + 1, 0.1, 0.1);
  EXPECT_THROW((void)gpu::make_book(big, mcr::Portfolio{std::vector<double>(big.size(), 1.0)}),
               std::invalid_argument);
}
