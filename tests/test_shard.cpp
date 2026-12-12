// Sharded risk runs: plan, shards over chunk ranges, merge in chunk order. The
// merged report must have the bits of one simulate_risk call.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_io.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

mcr::RiskJob three_asset_job(std::uint64_t paths) {
  mcr::RiskJob job;
  job.assets = {{100.0, 0.05, 0.25}, {40.0, 0.02, 0.4}, {250.0, 0.08, 0.15}};
  job.correlation = {{1.0, 0.5, -0.2}, {0.5, 1.0, 0.1}, {-0.2, 0.1, 1.0}};
  job.horizon = 10.0 / 252.0;
  job.positions = {10.0, -25.0, 3.0};
  job.paths = paths;
  job.seed = 61;
  job.confidences = {0.95, 0.999, 0.99};
  return job;
}

mcr::RiskJob short_basket_job(std::uint64_t paths) {
  mcr::RiskJob job;
  job.assets = {{100.0, 0.05, 0.6}, {90.0, 0.04, 0.6}, {110.0, 0.05, 0.55}};
  job.horizon = 1.0;
  job.positions = {-1.0, -1.1, -0.9};
  job.paths = paths;
  job.seed = 62;
  job.confidences = {0.99, 0.999};
  job.importance_sampling = true;
  job.shift_mixture = true;
  return job;
}

struct Case {
  const char* name;
  mcr::RiskJob job;
};

std::vector<Case> cases(std::uint64_t paths) {
  std::vector<Case> v;
  v.push_back({"plain", three_asset_job(paths)});
  v.push_back({"antithetic", three_asset_job(paths + paths % 2)});
  v.back().job.antithetic = true;
  v.push_back({"importance", three_asset_job(paths)});
  v.back().job.importance_sampling = true;
  v.push_back({"mixture", short_basket_job(paths)});
  v.push_back({"options", three_asset_job(paths)});
  v.back().job.options = {{0, mcr::OptionKind::call, 100.0, 0.25, -40.0},
                          {0, mcr::OptionKind::put, 100.0, 0.25, -50.0},
                          {1, mcr::OptionKind::put, 40.0, 10.0 / 252.0, 30.0}};
  v.back().job.rate = 0.03;
  v.back().job.importance_sampling = true;
  v.back().job.shift_mixture = true;
  return v;
}

mcr::RiskReport one_process(const mcr::RiskJob& job) {
  mcr::RiskOptions opt = job.risk_options();
  opt.tail_memory = mcr::TailMemory::full;
  return mcr::simulate_risk(job.model(), job.portfolio(), job.paths, job.seed, job.confidences,
                            nullptr, opt);
}

void expect_same(const mcr::RiskReport& a, const mcr::RiskReport& b, const std::string& what) {
  EXPECT_EQ(a.pnl.count(), b.pnl.count()) << what;
  EXPECT_TRUE(same_bits(a.pnl.mean(), b.pnl.mean())) << what;
  EXPECT_TRUE(same_bits(a.pnl.variance(), b.pnl.variance())) << what;
  EXPECT_TRUE(same_bits(a.mean_std_error, b.mean_std_error)) << what;
  EXPECT_EQ(a.shift_components, b.shift_components) << what;
  ASSERT_EQ(a.tails.size(), b.tails.size()) << what;
  for (std::size_t k = 0; k < a.tails.size(); ++k) {
    EXPECT_EQ(a.tails[k].tail_size, b.tails[k].tail_size) << what << ", tail " << k;
    EXPECT_TRUE(same_bits(a.tails[k].var, b.tails[k].var)) << what << ", tail " << k;
    EXPECT_TRUE(same_bits(a.tails[k].cvar, b.tails[k].cvar)) << what << ", tail " << k;
  }
}

// Runs every shard of k (on `pool` if given), hands them to the merge in a
// shuffled order, and returns the merge.
mcr::RiskMerge sharded(const mcr::RiskJob& job, const mcr::RiskPlan& plan, std::uint64_t k,
                       mcr::ThreadPool* pool, std::uint64_t shuffle_seed) {
  const auto model = job.model();
  const auto pf = job.portfolio();
  std::vector<mcr::RiskShard> shards;
  for (std::uint64_t i = 0; i < k; ++i)
    shards.push_back(mcr::run_risk_shard(model, pf, plan, mcr::shard_chunks(plan, i, k), pool));
  std::mt19937_64 gen(shuffle_seed);
  std::shuffle(shards.begin(), shards.end(), gen);
  return mcr::merge_risk_shards(plan, std::move(shards));
}

mcr::RiskPlan plan_for(const mcr::RiskJob& job, mcr::ThreadPool* pool = nullptr) {
  return mcr::plan_risk(job.model(), job.portfolio(), job.paths, job.seed, job.confidences, pool,
                        job.risk_options());
}

}  // namespace

TEST(Shards, MergedShardsMatchOneProcessBitForBit) {
  // Sizes: below the sample (pivot and brackets keep everything), the smallest
  // sampled run, and many chunks with a partial last one. Shard counts include
  // one, uneven splits and one shard per chunk.
  mcr::ThreadPool pool(3);
  for (std::uint64_t n : {std::uint64_t{5000}, mcr::detail::kMinSampled,
                          23 * mcr::kPathsPerChunk + 777}) {
    for (const Case& c : cases(n)) {
      const auto ref = one_process(c.job);
      const auto plan = plan_for(c.job);
      for (std::uint64_t k : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{7}, plan.chunks}) {
        const std::string what = std::string(c.name) + ", n=" + std::to_string(n) +
                                 ", shards=" + std::to_string(k);
        const auto merged = sharded(c.job, plan, k, k == 2 ? &pool : nullptr, k);
        EXPECT_TRUE(merged.missed.empty()) << what;
        expect_same(merged.report, ref, what);
      }
    }
  }
}

TEST(Shards, PlanIsTheSameWithAPool) {
  mcr::ThreadPool pool(4);
  for (const Case& c : cases(mcr::detail::kMinSampled + 2)) {
    const auto a = plan_for(c.job);
    const auto b = plan_for(c.job, &pool);
    EXPECT_EQ(mcr::risk_fingerprint(c.job, a), mcr::risk_fingerprint(c.job, b)) << c.name;
  }
}

TEST(Shards, NoConfidencesAndWideTails) {
  for (const Case& c : cases(mcr::detail::kMinSampled)) {
    mcr::RiskJob none = c.job;
    none.confidences.clear();
    const auto merged = sharded(none, plan_for(none), 3, nullptr, 1);
    expect_same(merged.report, one_process(none), std::string(c.name) + ", no confidences");
    EXPECT_EQ(merged.report.tail_values_kept, 0u) << c.name;
    mcr::RiskJob wide = c.job;
    wide.confidences = {0.6, 0.99};  // plain: a tail over a quarter of the values
    expect_same(sharded(wide, plan_for(wide), 3, nullptr, 2).report, one_process(wide),
                std::string(c.name) + ", wide tail");
  }
}

TEST(Shards, AMissedPivotIsWidenedToTheSameBits) {
  // Force the miss that real samples essentially never produce: a pivot below
  // every value keeps nothing, so the merge must report every confidence and
  // the widened rerun must give the one-process bits.
  for (const char* kind : {"plain", "antithetic"}) {
    mcr::RiskJob job = three_asset_job(30 * mcr::kPathsPerChunk);
    job.antithetic = std::string(kind) == "antithetic";
    auto plan = plan_for(job);
    ASSERT_TRUE(std::isfinite(plan.pivot));
    plan.pivot = -std::numeric_limits<double>::max();
    const auto missed = sharded(job, plan, 4, nullptr, 3);
    EXPECT_EQ(missed.missed, (std::vector<std::size_t>{0, 1, 2})) << kind;
    mcr::widen_plan(plan, missed.missed);
    const auto merged = sharded(job, plan, 4, nullptr, 4);
    EXPECT_TRUE(merged.missed.empty()) << kind;
    expect_same(merged.report, one_process(job), kind);
    EXPECT_EQ(merged.report.tail_values_kept, job.paths) << kind;
  }
}

TEST(Shards, AMissedBracketIsWidenedToTheWholeSampleAnswer) {
  // Move the 99.9% bracket far above VaR: only that confidence misses. Once
  // widened, it is measured over the whole sample, as weighted_tail_risks does
  // when its bracket misses; the other confidence keeps its bracketed answer.
  // (Whole-sample sums run in a different order, so they can differ from the
  // bracketed answer in the last bits; a single process that misses takes the
  // same fallback, so the two still agree.)
  for (const Case& c : {cases(30 * mcr::kPathsPerChunk)[2], cases(30 * mcr::kPathsPerChunk)[3]}) {
    auto plan = plan_for(c.job);
    plan.brackets[1] = {1e300, std::numeric_limits<double>::max()};
    const auto missed = sharded(c.job, plan, 3, nullptr, 5);
    EXPECT_EQ(missed.missed, std::vector<std::size_t>{1}) << c.name;
    mcr::widen_plan(plan, missed.missed);
    const auto merged = sharded(c.job, plan, 3, nullptr, 6);
    ASSERT_TRUE(merged.missed.empty()) << c.name;

    const auto ref = one_process(c.job);
    EXPECT_TRUE(same_bits(merged.report.tails[0].var, ref.tails[0].var)) << c.name;
    EXPECT_TRUE(same_bits(merged.report.tails[0].cvar, ref.tails[0].cvar)) << c.name;

    const auto n = static_cast<std::size_t>(c.job.paths);
    std::vector<double> x(n), w(n);
    mcr::simulate_pnl_shifted(c.job.model(), c.job.portfolio(), plan.mix, c.job.seed, 0,
                              c.job.paths, x, w);
    constexpr double kInf = std::numeric_limits<double>::infinity();
    auto whole = mcr::detail::split_weighted(x, w, -kInf, kInf, nullptr);
    mcr::TailRisk t{};
    ASSERT_TRUE(mcr::detail::weighted_tail_from(whole, {-kInf, kInf}, c.job.paths,
                                                c.job.confidences[1], t));
    EXPECT_TRUE(same_bits(merged.report.tails[1].var, t.var)) << c.name;
    EXPECT_TRUE(same_bits(merged.report.tails[1].cvar, t.cvar)) << c.name;
  }
}

TEST(Shards, ShardChunksTileTheRun) {
  mcr::RiskPlan plan;
  for (std::uint64_t chunks : {0u, 1u, 5u, 61u, 1000u}) {
    plan.chunks = chunks;
    for (std::uint64_t k : {1u, 2u, 3u, 7u, 64u}) {
      std::uint64_t next = 0, lo = chunks, hi = 0;
      for (std::uint64_t i = 0; i < k; ++i) {
        const auto r = mcr::shard_chunks(plan, i, k);
        EXPECT_EQ(r.first, next);
        lo = std::min(lo, r.last - r.first);
        hi = std::max(hi, r.last - r.first);
        next = r.last;
      }
      EXPECT_EQ(next, chunks);
      EXPECT_LE(hi - lo, 1u) << chunks << " chunks, " << k << " shards";
    }
  }
  EXPECT_THROW((void)mcr::shard_chunks(plan, 3, 3), std::invalid_argument);
}

TEST(Shards, MergeRejectsShardsThatDoNotCoverTheRunOnce) {
  const mcr::RiskJob job = three_asset_job(10 * mcr::kPathsPerChunk);
  const auto plan = plan_for(job);
  const auto model = job.model();
  const auto pf = job.portfolio();
  auto shard = [&](std::uint64_t a, std::uint64_t b) {
    return mcr::run_risk_shard(model, pf, plan, {a, b});
  };
  auto merge = [&](std::vector<mcr::RiskShard> s) {
    return mcr::merge_risk_shards(plan, std::move(s));
  };
  EXPECT_THROW((void)merge({shard(0, 4), shard(5, 10)}), std::invalid_argument);   // gap
  EXPECT_THROW((void)merge({shard(0, 6), shard(5, 10)}), std::invalid_argument);   // overlap
  EXPECT_THROW((void)merge({shard(0, 4), shard(4, 9)}), std::invalid_argument);    // short
  EXPECT_THROW((void)merge({shard(0, 10), shard(0, 10)}), std::invalid_argument);  // twice
  auto wrong = shard(4, 10);
  wrong.values.pop_back();
  EXPECT_THROW((void)merge({shard(0, 4), wrong}), std::invalid_argument);  // malformed
  EXPECT_THROW((void)mcr::run_risk_shard(model, pf, plan, {3, 11}), std::invalid_argument);
  EXPECT_NO_THROW((void)merge({shard(0, 4), shard(4, 4), shard(4, 10)}));  // empty shard
}

TEST(ShardFiles, RoundTripBitForBit) {
  for (const Case& c : cases(mcr::detail::kMinSampled)) {
    const auto plan = plan_for(c.job);
    const std::uint64_t fp = mcr::risk_fingerprint(c.job, plan);
    const auto shard = mcr::run_risk_shard(c.job.model(), c.job.portfolio(), plan,
                                           mcr::shard_chunks(plan, 1, 3));
    std::stringstream file;
    mcr::write_shard(file, fp, shard);
    const auto back = mcr::read_shard(file, fp);
    EXPECT_EQ(back.chunks.first, shard.chunks.first) << c.name;
    EXPECT_EQ(back.chunks.last, shard.chunks.last) << c.name;
    ASSERT_EQ(back.values.size(), shard.values.size()) << c.name;
    for (std::size_t i = 0; i < shard.values.size(); ++i) {
      EXPECT_EQ(back.values[i].count(), shard.values[i].count());
      EXPECT_TRUE(same_bits(back.values[i].mean(), shard.values[i].mean()));
      EXPECT_TRUE(same_bits(back.values[i].m2(), shard.values[i].m2()));
    }
    ASSERT_EQ(back.pair_means.size(), shard.pair_means.size()) << c.name;
    for (std::size_t i = 0; i < shard.pair_means.size(); ++i)
      EXPECT_TRUE(same_bits(back.pair_means[i].m2(), shard.pair_means[i].m2()));
    ASSERT_EQ(back.kept.size(), shard.kept.size()) << c.name;
    for (std::size_t i = 0; i < shard.kept.size(); ++i)
      ASSERT_TRUE(same_bits(back.kept[i], shard.kept[i])) << c.name;
    ASSERT_EQ(back.below.size(), shard.below.size()) << c.name;
    for (std::size_t k = 0; k < shard.below.size(); ++k) {
      ASSERT_EQ(back.below[k].size(), shard.below[k].size());
      for (std::size_t j = 0; j < shard.below[k].size(); ++j) {
        EXPECT_TRUE(same_bits(back.below[k][j].w, shard.below[k][j].w));
        EXPECT_TRUE(same_bits(back.below[k][j].wx, shard.below[k][j].wx));
        EXPECT_EQ(back.below[k][j].count, shard.below[k][j].count);
      }
      ASSERT_EQ(back.inside[k].size(), shard.inside[k].size());
      for (std::size_t j = 0; j < shard.inside[k].size(); ++j) {
        ASSERT_TRUE(same_bits(back.inside[k][j].x, shard.inside[k][j].x));
        ASSERT_TRUE(same_bits(back.inside[k][j].w, shard.inside[k][j].w));
      }
    }
  }
}

TEST(ShardFiles, DamagedOrForeignFilesAreRejected) {
  const mcr::RiskJob job = three_asset_job(6 * mcr::kPathsPerChunk);
  const auto plan = plan_for(job);
  const std::uint64_t fp = mcr::risk_fingerprint(job, plan);
  const auto shard = mcr::run_risk_shard(job.model(), job.portfolio(), plan, {1, 3});
  std::ostringstream out;
  mcr::write_shard(out, fp, shard);
  const std::string good = out.str();
  auto read = [&](const std::string& bytes, std::uint64_t want) {
    std::istringstream in(bytes);
    return mcr::read_shard(in, want);
  };
  EXPECT_NO_THROW((void)read(good, fp));
  // Every truncation, and a flipped bit anywhere (one position in 97, plus the
  // first and last bytes), is caught.
  for (std::size_t len = 0; len < good.size(); len += 1 + len / 8)
    EXPECT_THROW((void)read(good.substr(0, len), fp), std::runtime_error) << len;
  for (std::size_t at = 0; at < good.size(); at = at + 97 < good.size() || at == good.size() - 1
                                                       ? at + 97
                                                       : good.size() - 1) {
    std::string bad = good;
    bad[at] = static_cast<char>(bad[at] ^ 0x04);
    EXPECT_THROW((void)read(bad, fp), std::runtime_error) << at;
    if (at == good.size() - 1) break;
  }
  EXPECT_THROW((void)read(good, fp ^ 1), std::runtime_error);
}

TEST(ShardFiles, FingerprintFollowsTheJobAndThePlan) {
  const mcr::RiskJob job = three_asset_job(mcr::detail::kMinSampled);
  auto plan = plan_for(job);
  const std::uint64_t fp = mcr::risk_fingerprint(job, plan);
  mcr::RiskJob other = job;
  other.seed += 1;
  EXPECT_NE(mcr::risk_fingerprint(other, plan_for(other)), fp);
  other = job;
  other.positions[1] = -25.000000000000004;
  EXPECT_NE(mcr::risk_fingerprint(other, plan_for(other)), fp);
  other = job;
  other.rate = 0.01;
  EXPECT_NE(mcr::risk_fingerprint(other, plan), fp);
  other.options = {{2, mcr::OptionKind::call, 250.0, 1.0, 1.0}};
  const std::uint64_t with_call = mcr::risk_fingerprint(other, plan);
  other.options[0].kind = mcr::OptionKind::put;
  EXPECT_NE(mcr::risk_fingerprint(other, plan), with_call);
  mcr::widen_plan(plan, std::vector<std::size_t>{0});
  EXPECT_NE(mcr::risk_fingerprint(job, plan), fp);
}

TEST(Jobs, WriteAndReadBackExactly) {
  for (const Case& c : cases(123'457)) {
    mcr::RiskJob job = c.job;
    job.horizon = 0.1 + 0.2;  // a value with no short decimal form
    for (auto& opt : job.options) opt.expiry = std::max(opt.expiry, job.horizon);
    std::stringstream text;
    mcr::write_job(text, job);
    const mcr::RiskJob back = mcr::read_job(text);
    ASSERT_EQ(back.options.size(), job.options.size()) << c.name;
    for (std::size_t i = 0; i < job.options.size(); ++i) {
      EXPECT_EQ(back.options[i].asset, job.options[i].asset);
      EXPECT_EQ(back.options[i].kind, job.options[i].kind);
      EXPECT_EQ(back.options[i].strike, job.options[i].strike);
      EXPECT_EQ(back.options[i].expiry, job.options[i].expiry);
      EXPECT_EQ(back.options[i].quantity, job.options[i].quantity);
    }
    EXPECT_EQ(back.rate, job.rate);
    EXPECT_EQ(mcr::risk_fingerprint(back, plan_for(back)),
              mcr::risk_fingerprint(job, plan_for(job)))
        << c.name;
  }
}

TEST(Jobs, ReadsCommentsHexFloatsAndDefaults) {
  std::istringstream text(
      "# a comment\n"
      "asset 100 0.05 0.2   # trailing comment\n"
      "\n"
      "horizon 0x1p-2\n"
      "positions -3\n"
      "paths 1000\n");
  const mcr::RiskJob job = mcr::read_job(text);
  EXPECT_EQ(job.horizon, 0.25);
  EXPECT_EQ(job.positions, std::vector<double>{-3.0});
  EXPECT_EQ(job.seed, 0u);
  EXPECT_TRUE(job.confidences.empty());
  EXPECT_TRUE(job.correlation.empty());
  EXPECT_TRUE(std::isnan(job.importance_shift));
  EXPECT_TRUE(job.options.empty());
  EXPECT_EQ(job.rate, 0.0);
  EXPECT_EQ(job.model().size(), 1u);
}

TEST(Jobs, RejectsMalformedJobs) {
  const std::string base = "asset 100 0.05 0.2\nhorizon 1\npositions 1\npaths 10\n";
  for (const std::string& bad : {
           std::string("asset 100 0.05\nhorizon 1\npositions 1\npaths 10\n"),
           std::string("horizon 1\npositions 1\npaths 10\n"),
           base + "paths -5\n",
           base + "paths 1e6\n",
           base + "seed 1 2\n",
           base + "antithetic yes\n",
           base + "confidences 0.99 x\n",
           base + "volatility 0.2\n",
           base + "option straddle 0 100 1 1\n",
           base + "option call 0 100 1\n",
           base + "option call -1 100 1 1\n",
           base + "option put 0 100 1 x\n",
           base + "rate\n",
       }) {
    std::istringstream in(bad);
    EXPECT_THROW((void)mcr::read_job(in), std::invalid_argument) << bad;
  }
  std::istringstream rows(base + "correlation 1 0\n");
  EXPECT_THROW((void)mcr::read_job(rows).model(), std::invalid_argument);
  // An option on a missing asset reads, and is refused when the run starts.
  std::istringstream missing(base + "option call 3 100 1 1\n");
  const mcr::RiskJob job = mcr::read_job(missing);
  EXPECT_THROW((void)plan_for(job), std::invalid_argument);
}
