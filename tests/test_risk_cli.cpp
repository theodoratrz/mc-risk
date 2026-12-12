// The mcr_risk program end to end: worker processes, retries and merges must
// print the report a single process prints, bit for bit.

#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#ifndef MCR_RISK_BIN
#error "MCR_RISK_BIN must name the mcr_risk executable"
#endif

namespace {

namespace fs = std::filesystem;

struct Result {
  int status;
  std::string out;
  std::string err;
};

class RiskCli : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = fs::temp_directory_path() /
           ("mcr_risk_test_" + std::to_string(getpid()) + "_" +
            ::testing::UnitTest::GetInstance()->current_test_info()->name());
    fs::remove_all(dir_);
    fs::create_directories(dir_);
  }
  void TearDown() override { fs::remove_all(dir_); }

  std::string job(const std::string& name, const std::string& extra) {
    const fs::path p = dir_ / (name + ".txt");
    std::ofstream(p) << "asset 100 0.05 0.25\nasset 40 0.02 0.4\nasset 250 0.08 0.15\n"
                        "correlation 1 0.5 -0.2\ncorrelation 0.5 1 0.1\n"
                        "correlation -0.2 0.1 1\n"
                        "horizon 0.0396825\npositions 10 -25 3\nseed 7\n"
                        "confidences 0.95 0.99 0.999\n"
                     << extra;
    return p.string();
  }

  Result mcr_risk(const std::string& args) {
    const fs::path err = dir_ / "stderr.txt";
    const std::string cmd = std::string(MCR_RISK_BIN) + " " + args + " 2>" + err.string();
    FILE* p = popen(cmd.c_str(), "r");
    EXPECT_NE(p, nullptr);
    Result r{};
    char buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, p)) > 0;) r.out.append(buf, n);
    const int st = pclose(p);
    r.status = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    std::ifstream e(err);
    r.err.assign(std::istreambuf_iterator<char>(e), {});
    return r;
  }

  static int count(const std::string& text, const std::string& word) {
    int n = 0;
    for (auto at = text.find(word); at != std::string::npos; at = text.find(word, at + 1)) ++n;
    return n;
  }

  fs::path dir_;
};

}  // namespace

TEST_F(RiskCli, ShardedRunsPrintTheSingleProcessReport) {
  const std::pair<const char*, const char*> kinds[] = {
      {"plain", "paths 300001\n"},
      {"antithetic", "paths 300002\nantithetic 1\n"},
      {"importance", "paths 300001\nimportance_sampling 1\n"},
      {"mixture", "paths 200000\nimportance_sampling 1\nshift_mixture 1\n"},
      {"options", "paths 200000\nimportance_sampling 1\nshift_mixture 1\nrate 0.03\n"
                  "option call 0 100 0.25 -40\noption put 0 100 0.25 -50\n"},
  };
  for (const auto& [name, extra] : kinds) {
    const std::string j = job(name, extra);
    const Result single = mcr_risk("single " + j + " --threads 2");
    ASSERT_EQ(single.status, 0) << name << ": " << single.err;
    EXPECT_NE(single.out.find("tail 0.999"), std::string::npos) << name;
    const Result run = mcr_risk("run " + j + " --shards 5 --jobs 2 --threads 1");
    ASSERT_EQ(run.status, 0) << name << ": " << run.err;
    EXPECT_EQ(run.out, single.out) << name;
  }
}

TEST_F(RiskCli, FailedWorkersAreRetried) {
  // A crash, a hang past the timeout, and truncated and corrupted files (the
  // corrupt one twice): each is detected, run again, and the report is unchanged.
  const std::string j = job("faults", "paths 300000\n");
  const Result single = mcr_risk("single " + j);
  ASSERT_EQ(single.status, 0) << single.err;
  const Result run = mcr_risk("run " + j +
                              " --shards 6 --jobs 3 --threads 1 --timeout 3 --fail 0:crash"
                              " --fail 2:truncate --fail 3:corrupt:2 --fail 5:hang");
  ASSERT_EQ(run.status, 0) << run.err;
  EXPECT_EQ(run.out, single.out);
  EXPECT_EQ(count(run.err, "failed"), 5) << run.err;
  EXPECT_EQ(count(run.err, "exited with status 70"), 1) << run.err;
  EXPECT_EQ(count(run.err, "checksum mismatch"), 3) << run.err;
  EXPECT_EQ(count(run.err, "timed out"), 1) << run.err;
}

TEST_F(RiskCli, GivesUpWhenRetriesRunOut) {
  const std::string j = job("give_up", "paths 100000\n");
  const Result run = mcr_risk("run " + j + " --shards 3 --retries 1 --fail 1:crash:2");
  EXPECT_EQ(run.status, 1);
  EXPECT_TRUE(run.out.empty());
  EXPECT_NE(run.err.find("shard 1 failed 2 times"), std::string::npos) << run.err;
}

TEST_F(RiskCli, ShardsRunByHandMergeInAnyOrder) {
  const std::string j = job("by_hand", "paths 300000\nimportance_sampling 1\n");
  const Result single = mcr_risk("single " + j);
  ASSERT_EQ(single.status, 0) << single.err;
  std::string files[3];
  for (int i = 0; i < 3; ++i) {
    files[i] = (dir_ / ("s" + std::to_string(i) + ".bin")).string();
    const Result r = mcr_risk("shard " + j + " --shard " + std::to_string(i) + "/3 --out " +
                              files[i]);
    ASSERT_EQ(r.status, 0) << r.err;
  }
  const Result merged = mcr_risk("merge " + j + " " + files[2] + " " + files[0] + " " + files[1]);
  ASSERT_EQ(merged.status, 0) << merged.err;
  EXPECT_EQ(merged.out, single.out);

  const Result missing = mcr_risk("merge " + j + " " + files[0] + " " + files[2]);
  EXPECT_EQ(missing.status, 2) << missing.err;
  const std::string other = job("other", "paths 300000\nimportance_sampling 1\nseed 8\n");
  const Result foreign = mcr_risk("merge " + other + " " + files[0] + " " + files[1] + " " +
                                  files[2]);
  EXPECT_EQ(foreign.status, 1);
  EXPECT_NE(foreign.err.find("another job or plan"), std::string::npos) << foreign.err;
}

TEST_F(RiskCli, RejectsBadJobsAndUsage) {
  EXPECT_EQ(mcr_risk("single " + job("bad", "paths 1000\nvolatility 3\n")).status, 2);
  EXPECT_EQ(mcr_risk("single " + (dir_ / "missing.txt").string()).status, 2);
  EXPECT_EQ(mcr_risk("run " + job("no_shards", "paths 1000\n")).status, 2);
  EXPECT_EQ(mcr_risk("shard " + job("bad_shard", "paths 1000\n") + " --shard 3/3 --out x").status,
            2);
  EXPECT_EQ(mcr_risk("frobnicate " + job("cmd", "paths 1000\n")).status, 2);
#if !defined(MCR_RISK_HAS_CUDA)
  // --gpu in a build without CUDA is a usage error.
  EXPECT_EQ(mcr_risk("single " + job("gpu", "paths 1000\n") + " --gpu 0").status, 2);
  EXPECT_EQ(mcr_risk("run " + job("gpus", "paths 1000\n") + " --shards 2 --gpu 0,1").status, 2);
#endif
  EXPECT_EQ(mcr_risk("single " + job("late", "paths 1000\noption call 0 100 0.001 1\n")).status,
            2);
}
