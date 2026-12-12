// The CUDA backend against the CPU: every path's P&L and weight, every shard
// and every report, bit for bit. Skipped when no CUDA device is present.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/cuda.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

using mcr::OptionKind;

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

#define SKIP_WITHOUT_GPU()                                         \
  do {                                                             \
    if (!mcr::cuda::available()) GTEST_SKIP() << "no CUDA device"; \
  } while (0)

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

// Odd and even asset counts (odd ones use only the cosine of the last block),
// long/short books, options of both kinds, one expiring at the horizon.
std::vector<Book> books() {
  std::vector<Book> out;
  for (std::size_t n : {1u, 2u, 3u, 5u, 8u, 13u}) {
    auto model = equicorrelated(n, 0.3, 10.0 / 252.0);
    mcr::Portfolio pf;
    for (std::size_t i = 0; i < n; ++i) pf.quantity.push_back(i % 3 == 2 ? -80.0 : 100.0);
    out.push_back({std::to_string(n) + " assets", std::move(model), std::move(pf)});
  }
  auto model = equicorrelated(3, 0.4, 10.0 / 252.0);
  const double h = model.horizon();
  mcr::Portfolio pf{{10.0, 0.0, -3.0},
                    {{0, OptionKind::call, 50.0, 0.25, -40.0},
                     {0, OptionKind::put, 50.0, 0.25, -50.0},
                     {1, OptionKind::put, 60.0, h, 30.0},
                     {2, OptionKind::call, 75.0, 1.0, 20.0}},
                    0.03};
  out.push_back({"options", std::move(model), std::move(pf)});
  return out;
}

// A short basket over a year: a mixture with several components.
Book short_basket() {
  return {"short basket",
          mcr::CorrelatedGbm(std::vector<mcr::Asset>(4, {100.0, 0.05, 0.6}),
                             mcr::Matrix::identity(4), 1.0),
          mcr::Portfolio{{-1.0, -1.0, -1.0, -1.0}}};
}

// Paths across several slabs and a partial last chunk, from a nonzero start.
constexpr std::uint64_t kFirst = 1000;
constexpr std::uint64_t kLast = kFirst + 3 * mcr::kPathsPerChunk + 77;

void expect_same_moments(const std::vector<mcr::Moments>& a, const std::vector<mcr::Moments>& b,
                         const std::string& what) {
  ASSERT_EQ(a.size(), b.size()) << what;
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].count(), b[i].count()) << what << " chunk " << i;
    EXPECT_TRUE(same_bits(a[i].mean(), b[i].mean())) << what << " chunk " << i;
    EXPECT_TRUE(same_bits(a[i].m2(), b[i].m2())) << what << " chunk " << i;
  }
}

void expect_same_shard(const mcr::RiskShard& gpu, const mcr::RiskShard& cpu,
                       const std::string& what) {
  EXPECT_EQ(gpu.chunks.first, cpu.chunks.first) << what;
  EXPECT_EQ(gpu.chunks.last, cpu.chunks.last) << what;
  expect_same_moments(gpu.values, cpu.values, what + " values");
  expect_same_moments(gpu.pair_means, cpu.pair_means, what + " pair means");
  EXPECT_TRUE(same(gpu.kept, cpu.kept)) << what << ": " << gpu.kept.size() << " kept vs "
                                        << cpu.kept.size();
  ASSERT_EQ(gpu.below.size(), cpu.below.size()) << what;
  for (std::size_t k = 0; k < gpu.below.size(); ++k) {
    ASSERT_EQ(gpu.below[k].size(), cpu.below[k].size()) << what;
    for (std::size_t j = 0; j < gpu.below[k].size(); ++j) {
      EXPECT_TRUE(same_bits(gpu.below[k][j].w, cpu.below[k][j].w)) << what << " " << k << " " << j;
      EXPECT_TRUE(same_bits(gpu.below[k][j].wx, cpu.below[k][j].wx)) << what << " " << k << " " << j;
      EXPECT_EQ(gpu.below[k][j].count, cpu.below[k][j].count) << what << " " << k << " " << j;
    }
  }
  ASSERT_EQ(gpu.inside.size(), cpu.inside.size()) << what;
  for (std::size_t k = 0; k < gpu.inside.size(); ++k) {
    ASSERT_EQ(gpu.inside[k].size(), cpu.inside[k].size()) << what << " confidence " << k;
    for (std::size_t i = 0; i < gpu.inside[k].size(); ++i) {
      ASSERT_TRUE(same_bits(gpu.inside[k][i].x, cpu.inside[k][i].x)) << what << " " << k << " " << i;
      ASSERT_TRUE(same_bits(gpu.inside[k][i].w, cpu.inside[k][i].w)) << what << " " << k << " " << i;
    }
  }
}

void expect_same_report(const mcr::RiskReport& gpu, const mcr::RiskReport& cpu,
                        const std::string& what) {
  EXPECT_EQ(gpu.pnl.count(), cpu.pnl.count()) << what;
  EXPECT_TRUE(same_bits(gpu.pnl.mean(), cpu.pnl.mean())) << what;
  EXPECT_TRUE(same_bits(gpu.pnl.variance(), cpu.pnl.variance())) << what;
  EXPECT_TRUE(same_bits(gpu.mean_std_error, cpu.mean_std_error)) << what;
  EXPECT_EQ(gpu.shift_components, cpu.shift_components) << what;
  ASSERT_EQ(gpu.tails.size(), cpu.tails.size()) << what;
  for (std::size_t k = 0; k < gpu.tails.size(); ++k) {
    EXPECT_EQ(gpu.tails[k].tail_size, cpu.tails[k].tail_size) << what << " tail " << k;
    EXPECT_TRUE(same_bits(gpu.tails[k].var, cpu.tails[k].var))
        << what << " tail " << k << ": " << gpu.tails[k].var << " vs " << cpu.tails[k].var;
    EXPECT_TRUE(same_bits(gpu.tails[k].cvar, cpu.tails[k].cvar))
        << what << " tail " << k << ": " << gpu.tails[k].cvar << " vs " << cpu.tails[k].cvar;
  }
}

struct RiskRun {
  std::string name;
  Book book;
  mcr::RiskOptions opt;
};

std::vector<RiskRun> runs() {
  std::vector<RiskRun> out;
  auto all = books();
  out.push_back({"plain", all[3], {}});
  out.push_back({"antithetic", all[3], {}});
  out.back().opt.antithetic = true;
  out.push_back({"importance", all[3], {}});
  out.back().opt.importance_sampling = true;
  out.push_back({"mixture", short_basket(), {}});
  out.back().opt.importance_sampling = true;
  out.back().opt.shift_mixture = true;
  out.push_back({"options", all.back(), {}});
  out.push_back({"options mixture", all.back(), {}});
  out.back().opt.importance_sampling = true;
  out.back().opt.shift_mixture = true;
  return out;
}

}  // namespace

TEST(Cuda, DeviceIsNamed) {
  SKIP_WITHOUT_GPU();
  EXPECT_FALSE(mcr::cuda::device_name().empty());
  std::printf("CUDA device: %s\n", mcr::cuda::device_name().c_str());
}

TEST(Cuda, PathsMatchTheCpuBitForBit) {
  SKIP_WITHOUT_GPU();
  for (const Book& b : books())
    for (std::uint64_t slab : {std::uint64_t{1}, std::uint64_t{256}}) {
      mcr::cuda::GpuOptions g;
      g.slab_chunks = slab;
      std::vector<double> cpu(kLast - kFirst), gpu(kLast - kFirst);
      mcr::simulate_pnl(b.model, b.pf, 42, kFirst, kLast, cpu);
      mcr::cuda::simulate_pnl(b.model, b.pf, 42, kFirst, kLast, gpu, g);
      for (std::size_t i = 0; i < cpu.size(); ++i)
        ASSERT_TRUE(same_bits(gpu[i], cpu[i]))
            << b.name << ", path " << kFirst + i << ": " << gpu[i] << " vs " << cpu[i];
    }
}

TEST(Cuda, AntitheticPairsMatchTheCpuBitForBit) {
  SKIP_WITHOUT_GPU();
  for (const Book& b : books()) {
    std::vector<double> cpu(2 * (kLast - kFirst)), gpu(2 * (kLast - kFirst));
    mcr::simulate_pnl_antithetic(b.model, b.pf, 43, kFirst, kLast, cpu);
    mcr::cuda::simulate_pnl_antithetic(b.model, b.pf, 43, kFirst, kLast, gpu);
    EXPECT_TRUE(same(gpu, cpu)) << b.name;
  }
}

TEST(Cuda, ShiftedPathsAndWeightsMatchTheCpuBitForBit) {
  SKIP_WITHOUT_GPU();
  std::vector<Book> all = books();
  all.push_back(short_basket());
  for (const Book& b : all) {
    const mcr::ShiftMixture single({mcr::loss_shift(b.model, b.pf, 3.0)}, {1.0});
    const mcr::ShiftMixture fitted = mcr::fit_shift_mixture(b.model, b.pf, 0.999, 7);
    for (const mcr::ShiftMixture* mix : {&single, &fitted}) {
      const std::string what = b.name + (mix == &single ? ", one shift" : ", mixture of " +
                                                                         std::to_string(mix->size()));
      std::vector<double> cx(kLast - kFirst), cw(kLast - kFirst), gx(cx.size()), gw(cw.size());
      mcr::simulate_pnl_shifted(b.model, b.pf, *mix, 44, kFirst, kLast, cx, cw);
      mcr::cuda::simulate_pnl_shifted(b.model, b.pf, *mix, 44, kFirst, kLast, gx, gw);
      EXPECT_TRUE(same(gx, cx)) << what << " P&L";
      EXPECT_TRUE(same(gw, cw)) << what << " weights";
    }
  }
}

TEST(Cuda, ShardsMatchTheCpuBitForBit) {
  SKIP_WITHOUT_GPU();
  mcr::ThreadPool pool(4);
  const double conf[] = {0.95, 0.999, 0.99};
  for (const RiskRun& r : runs()) {
    // Below the sample (pivot +inf, brackets everything) and above it.
    for (std::uint64_t n : {std::uint64_t{50'001}, std::uint64_t{700'000}}) {
      const std::uint64_t paths = r.opt.antithetic ? n + n % 2 : n;
      const mcr::RiskPlan plan =
          mcr::plan_risk(r.book.model, r.book.pf, paths, 9, conf, &pool, r.opt);
      const mcr::ChunkRange ranges[] = {{0, plan.chunks}, {1, plan.chunks / 2}, {2, 2}};
      for (const mcr::ChunkRange range : ranges)
        for (std::uint64_t slab : {std::uint64_t{1}, std::uint64_t{3}, std::uint64_t{256}}) {
          mcr::cuda::GpuOptions g;
          g.slab_chunks = slab;
          const std::string what = r.name + ", " + std::to_string(paths) + " paths, chunks [" +
                                   std::to_string(range.first) + ", " +
                                   std::to_string(range.last) + "), slab " + std::to_string(slab);
          expect_same_shard(mcr::cuda::run_risk_shard(r.book.model, r.book.pf, plan, range, g),
                            mcr::run_risk_shard(r.book.model, r.book.pf, plan, range, &pool),
                            what);
        }
    }
  }
}

TEST(Cuda, ReportsMatchSimulateRiskBitForBit) {
  SKIP_WITHOUT_GPU();
  mcr::ThreadPool pool(4);
  const double conf[] = {0.99, 0.999};
  for (const RiskRun& r : runs())
    for (std::uint64_t n : {std::uint64_t{1'000}, std::uint64_t{300'001}, std::uint64_t{2'000'000}}) {
      const std::uint64_t paths = r.opt.antithetic ? n + n % 2 : n;
      const std::string what = r.name + ", " + std::to_string(paths) + " paths";
      expect_same_report(
          mcr::cuda::simulate_risk(r.book.model, r.book.pf, paths, 11, conf, &pool, r.opt),
          mcr::simulate_risk(r.book.model, r.book.pf, paths, 11, conf, &pool, r.opt), what);
    }
  // No confidences: moments only.
  const RiskRun plain = runs()[0];
  expect_same_report(
      mcr::cuda::simulate_risk(plain.book.model, plain.book.pf, 100'000, 12, {}, nullptr),
      mcr::simulate_risk(plain.book.model, plain.book.pf, 100'000, 12, {}, nullptr),
      "no confidences");
}

TEST(Cuda, GpuAndCpuShardsMergeTogether) {
  SKIP_WITHOUT_GPU();
  const double conf[] = {0.99, 0.999};
  for (const RiskRun& r : runs()) {
    const mcr::RiskPlan plan = mcr::plan_risk(r.book.model, r.book.pf, 1'000'000, 13, conf,
                                              nullptr, r.opt);
    std::vector<mcr::RiskShard> shards;
    for (std::uint64_t i = 0; i < 4; ++i) {
      const mcr::ChunkRange range = mcr::shard_chunks(plan, i, 4);
      shards.push_back(i % 2 == 0 ? mcr::cuda::run_risk_shard(r.book.model, r.book.pf, plan, range)
                                  : mcr::run_risk_shard(r.book.model, r.book.pf, plan, range));
    }
    const mcr::RiskMerge merged = mcr::merge_risk_shards(plan, std::move(shards));
    ASSERT_TRUE(merged.missed.empty()) << r.name;
    expect_same_report(merged.report,
                       mcr::simulate_risk(r.book.model, r.book.pf, 1'000'000, 13, conf, nullptr,
                                          r.opt),
                       r.name);
  }
}

TEST(Cuda, AMissedPivotIsWidenedLikeTheCpu) {
  SKIP_WITHOUT_GPU();
  const RiskRun r = runs()[0];
  const double conf[] = {0.99};
  mcr::RiskPlan plan = mcr::plan_risk(r.book.model, r.book.pf, 500'000, 14, conf);
  plan.pivot = -1e300;  // keeps nothing: the merge must say it missed
  auto gpu = mcr::merge_risk_shards(
      plan, {mcr::cuda::run_risk_shard(r.book.model, r.book.pf, plan, {0, plan.chunks})});
  auto cpu = mcr::merge_risk_shards(
      plan, {mcr::run_risk_shard(r.book.model, r.book.pf, plan, {0, plan.chunks})});
  EXPECT_EQ(gpu.missed, cpu.missed);
  ASSERT_FALSE(gpu.missed.empty());
  mcr::widen_plan(plan, gpu.missed);
  gpu = mcr::merge_risk_shards(
      plan, {mcr::cuda::run_risk_shard(r.book.model, r.book.pf, plan, {0, plan.chunks})});
  ASSERT_TRUE(gpu.missed.empty());
  expect_same_report(gpu.report, mcr::simulate_risk(r.book.model, r.book.pf, 500'000, 14, conf),
                     "widened");
}

TEST(Cuda, RejectsWhatItCannotRun) {
  SKIP_WITHOUT_GPU();
  const auto big = equicorrelated(mcr::cuda::kMaxAssets + 1, 0.1, 0.1);
  const mcr::Portfolio pf{std::vector<double>(big.size(), 1.0)};
  std::vector<double> out(10);
  EXPECT_THROW(mcr::cuda::simulate_pnl(big, pf, 1, 0, 10, out), std::invalid_argument);
  const Book b = books()[0];
  EXPECT_THROW(mcr::cuda::simulate_pnl(b.model, b.pf, 1, 0, 11, out), std::invalid_argument);
  mcr::cuda::GpuOptions g;
  g.device = 1 << 20;
  EXPECT_THROW(mcr::cuda::simulate_pnl(b.model, b.pf, 1, 0, 10, out, g), std::runtime_error);
  g = {};
  g.slab_chunks = 0;
  EXPECT_THROW(mcr::cuda::simulate_pnl(b.model, b.pf, 1, 0, 10, out, g), std::invalid_argument);
  const mcr::RiskPlan plan = mcr::plan_risk(b.model, b.pf, 1000, 1, {});
  EXPECT_THROW((void)mcr::cuda::run_risk_shard(b.model, b.pf, plan, {0, plan.chunks + 1}),
               std::invalid_argument);
}

namespace {

// Runs mcr_risk with `args`; returns its standard output, or "exit N" on failure.
std::string mcr_risk(const std::string& args) {
  std::FILE* p = popen((std::string(MCR_RISK_BIN) + " " + args + " 2>&1").c_str(), "r");
  if (p == nullptr) return "popen failed";
  std::string out;
  char buf[4096];
  while (std::fgets(buf, sizeof buf, p) != nullptr) out += buf;
  const int st = pclose(p);
  return st == 0 ? out : "exit " + std::to_string(st) + ": " + out;
}

}  // namespace

TEST(Cuda, CommandLinePrintsTheSameReportOnTheGpu) {
  SKIP_WITHOUT_GPU();
  const auto dir = std::filesystem::temp_directory_path() / "mcr_cuda_cli_test";
  std::filesystem::create_directories(dir);
  const std::string kinds[] = {"", "importance_sampling 1\nshift_mixture 1\n",
                               "option call 0 100 0.25 -40\noption put 0 100 0.25 -50\nrate 0.03\n"};
  int n = 0;
  for (const std::string& extra : kinds) {
    const auto job = dir / ("job" + std::to_string(n++) + ".txt");
    std::ofstream(job) << "asset 100 0.05 0.25\nasset 40 0.02 0.4\nasset 250 0.08 0.15\n"
                          "correlation 1 0.5 -0.2\ncorrelation 0.5 1 0.1\ncorrelation -0.2 0.1 1\n"
                          "horizon 0.0396825\npositions 10 -25 3\nseed 7\npaths 300000\n"
                          "confidences 0.95 0.99 0.999\n"
                       << extra;
    const std::string cpu = mcr_risk("single " + job.string() + " --threads 2");
    ASSERT_EQ(cpu.rfind("exit", 0), std::string::npos) << cpu;
    EXPECT_EQ(mcr_risk("single " + job.string() + " --gpu 0"), cpu) << extra;
    EXPECT_EQ(mcr_risk("run " + job.string() + " --shards 3 --jobs 2 --gpu 0"), cpu) << extra;
  }
  std::filesystem::remove_all(dir);
}
