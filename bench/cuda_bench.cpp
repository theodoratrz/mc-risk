// GPU against CPU on the same risk runs: wall time of simulate_risk (VaR and
// CVaR at 99% and 99.9%) on the 10-asset book of examples/ten-assets.job, plain,
// importance-sampled and with options, and whether the reports agree to the
// bit. Usage: mcr_cuda_bench [paths] [cpu threads]

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "mcr/cuda.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

namespace {

bool same_report(const mcr::RiskReport& a, const mcr::RiskReport& b) {
  auto same = [](double x, double y) { return std::memcmp(&x, &y, sizeof x) == 0; };
  if (a.pnl.count() != b.pnl.count() || !same(a.pnl.mean(), b.pnl.mean()) ||
      !same(a.pnl.variance(), b.pnl.variance()) || a.tails.size() != b.tails.size())
    return false;
  for (std::size_t k = 0; k < a.tails.size(); ++k)
    if (!same(a.tails[k].var, b.tails[k].var) || !same(a.tails[k].cvar, b.tails[k].cvar))
      return false;
  return true;
}

template <class F>
double best_of_3(F&& f) {
  double best = 1e300;
  for (int i = 0; i < 3; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  if (!mcr::cuda::available()) {
    std::fprintf(stderr, "no CUDA device\n");
    return 1;
  }
  const std::uint64_t paths = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 100'000'000;
  const unsigned threads =
      argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : std::thread::hardware_concurrency();
  constexpr std::size_t n = 10;
  mcr::Matrix rho(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
  const mcr::CorrelatedGbm model(std::vector<mcr::Asset>(n, {100.0, 0.05, 0.2}), rho,
                                 10.0 / 252.0);
  mcr::Portfolio linear{std::vector<double>(n, 1.0)};
  mcr::Portfolio options = linear;
  options.rate = 0.03;
  for (std::size_t k = 0; k < n; ++k)
    options.options.push_back({k, k % 2 == 0 ? mcr::OptionKind::call : mcr::OptionKind::put,
                               100.0, 0.25, -1.0});
  const double conf[] = {0.99, 0.999};
  mcr::ThreadPool pool(threads);

  std::printf("%s; CPU %u threads; %llu paths, 10 assets, VaR and CVaR at 99%% and 99.9%%\n",
              mcr::cuda::device_name().c_str(), threads,
              static_cast<unsigned long long>(paths));
  struct Case {
    const char* name;
    const mcr::Portfolio* pf;
    bool importance;
  };
  for (const Case& c : {Case{"plain", &linear, false}, Case{"importance sampling", &linear, true},
                        Case{"10 options", &options, false}}) {
    mcr::RiskOptions opt;
    opt.importance_sampling = c.importance;
    mcr::RiskReport cpu, gpu;
    const double t_cpu = best_of_3(
        [&] { cpu = mcr::simulate_risk(model, *c.pf, paths, 42, conf, &pool, opt); });
    const double t_gpu = best_of_3(
        [&] { gpu = mcr::cuda::simulate_risk(model, *c.pf, paths, 42, conf, &pool, opt); });
    std::printf("%-20s CPU %7.3f s  GPU %7.3f s  %5.1fx  %s\n", c.name, t_cpu, t_gpu,
                t_cpu / t_gpu, same_report(cpu, gpu) ? "same bits" : "DIFFERENT BITS");
  }
  return 0;
}
