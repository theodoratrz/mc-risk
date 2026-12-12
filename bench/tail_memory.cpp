// Peak memory and wall time of one simulate_risk run, full or bounded tail
// memory. Peak RSS needs a fresh process per measurement, so this is a small
// program rather than a Google Benchmark case.
//
//   mcr_tail_memory full|bounded plain|antithetic|importance N_PATHS
//
// 10 equicorrelated assets (rho 0.3, vol 20%, 10 days), unit long positions,
// VaR and CVaR at 99% and 99.9%, a pool of hardware_concurrency threads. Prints
// one line; the VaR and CVaR printed must be the same in both modes.

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s full|bounded plain|antithetic|importance N_PATHS\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1], kind = argv[2];
  const std::uint64_t n = std::strtoull(argv[3], nullptr, 10);

  constexpr std::size_t kAssets = 10;
  mcr::Matrix rho(kAssets, kAssets);
  for (std::size_t i = 0; i < kAssets; ++i)
    for (std::size_t j = 0; j < kAssets; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
  const mcr::CorrelatedGbm model(std::vector<mcr::Asset>(kAssets, {100.0, 0.05, 0.2}), rho,
                                 10.0 / 252.0);
  const mcr::Portfolio pf{std::vector<double>(kAssets, 1.0)};
  const double conf[] = {0.99, 0.999};

  mcr::RiskOptions opt;
  opt.antithetic = kind == "antithetic";
  opt.importance_sampling = kind == "importance";
  opt.tail_memory = mode == "bounded" ? mcr::TailMemory::bounded : mcr::TailMemory::full;
  mcr::ThreadPool pool(std::thread::hardware_concurrency());

  const auto t0 = std::chrono::steady_clock::now();
  const auto r = mcr::simulate_risk(model, pf, n, 42, conf, &pool, opt);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
  const double peak_mb = static_cast<double>(u.ru_maxrss) / (1024.0 * 1024.0);  // bytes
#else
  const double peak_mb = static_cast<double>(u.ru_maxrss) / 1024.0;  // KiB
#endif
  std::printf("%-7s %-10s n=%llu time=%.3fs peak=%.1fMB kept=%llu var99=%.17g cvar999=%.17g\n",
              mode.c_str(), kind.c_str(), static_cast<unsigned long long>(n), s, peak_mb,
              static_cast<unsigned long long>(r.tail_values_kept), r.tails[0].var,
              r.tails[1].cvar);
}
