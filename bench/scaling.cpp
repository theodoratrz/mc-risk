// Strong scaling of the two ThreadPool backends: wall time of a fixed workload
// for 1 to max_threads threads, std::thread pool against OpenMP (when built
// with MCR_OPENMP), plus the serial path (no pool) as the baseline. One CSV
// row per repetition on stdout; bench/run_scaling.sh adds the machine details
// and docs/plots/make_plots.py draws speedup and efficiency.
//
//   mcr_scaling [max_threads (default: hardware threads)] [repetitions (default 5)]
//
// Workloads (the same as the README's thread table):
//   gbm-call  price_gbm, ATM call, 10M paths
//   risk-10   simulate_risk, 10 equicorrelated assets, 2M paths, VaR/CVaR at 99%
// Each (workload, threads) point runs the backends alternately, after one
// untimed warm-up each, so slow drift in the machine's state hits both alike.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "mcr/gbm.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

using Clock = std::chrono::steady_clock;

mcr::CorrelatedGbm equicorrelated_model(std::size_t n) {
  std::vector<mcr::Asset> assets;
  mcr::Matrix rho(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    assets.push_back({100.0 + static_cast<double>(i), 0.05, 0.2 + 0.01 * static_cast<double>(i % 10)});
    for (std::size_t j = 0; j < n; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
  }
  return mcr::CorrelatedGbm(std::move(assets), rho, 10.0 / 252.0);
}

struct Workload {
  const char* name;
  std::uint64_t paths;
};

// Returns a result (price or VaR), printed with each row, so the work cannot
// be optimised away and every backend can be seen to give the same bits.
double run(const char* name, std::uint64_t paths, mcr::ThreadPool* pool) {
  if (std::strcmp(name, "gbm-call") == 0) {
    const mcr::bs::Params p{100.0, 100.0, 0.05, 0.20, 1.0};
    return mcr::price_gbm(p, mcr::CallPayoff{p.strike}, paths, 42, pool).price;
  }
  static const auto model = equicorrelated_model(10);
  static const mcr::Portfolio pf{std::vector<double>(10, 1.0)};
  const double conf[] = {0.99};
  return mcr::simulate_risk(model, pf, paths, 42, conf, pool).tails[0].var;
}

double seconds(const char* name, std::uint64_t paths, mcr::ThreadPool* pool, double& result) {
  const auto t0 = Clock::now();
  result = run(name, paths, pool);
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  const auto hw = std::max(1u, std::thread::hardware_concurrency());
  const std::size_t max_threads = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : hw;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  if (max_threads == 0 || reps <= 0) {
    std::fprintf(stderr, "usage: %s [max_threads] [repetitions]\n", argv[0]);
    return 2;
  }
  std::vector<mcr::ThreadPool::Backend> backends{mcr::ThreadPool::Backend::threads};
  if (mcr::ThreadPool::openmp_available()) backends.push_back(mcr::ThreadPool::Backend::openmp);

  std::printf("workload,backend,threads,paths,rep,seconds,result\n");
  const Workload workloads[] = {{"gbm-call", 10'000'000}, {"risk-10", 2'000'000}};
  for (const auto& w : workloads) {
    double result = 0.0;
    (void)seconds(w.name, w.paths, nullptr, result);  // warm-up
    for (int r = 0; r < reps; ++r) {
      const double s = seconds(w.name, w.paths, nullptr, result);
      std::printf("%s,serial,0,%llu,%d,%.6f,%.17g\n", w.name,
                  static_cast<unsigned long long>(w.paths), r, s, result);
    }
    for (std::size_t t = 1; t <= max_threads; ++t) {
      std::vector<std::unique_ptr<mcr::ThreadPool>> pools;
      for (auto b : backends) {
        pools.push_back(std::make_unique<mcr::ThreadPool>(t, b));
        (void)seconds(w.name, w.paths, pools.back().get(), result);  // warm-up
      }
      for (int r = 0; r < reps; ++r)
        for (std::size_t b = 0; b < pools.size(); ++b) {
          const double s = seconds(w.name, w.paths, pools[b].get(), result);
          std::printf("%s,%s,%zu,%llu,%d,%.6f,%.17g\n", w.name,
                      backends[b] == mcr::ThreadPool::Backend::openmp ? "openmp" : "threads", t,
                      static_cast<unsigned long long>(w.paths), r, s, result);
        }
    }
  }
  return 0;
}
