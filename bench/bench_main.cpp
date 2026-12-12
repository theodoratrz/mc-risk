#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "mcr/gbm.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/philox.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

static void BM_PhiloxBlock(benchmark::State& st) {
  mcr::Philox4x32::Counter c{0, 0, 0, 0};
  const mcr::Philox4x32::Key k{1, 2};
  for (auto _ : st) {
    c[0]++;
    auto o = mcr::Philox4x32::generate(c, k);
    benchmark::DoNotOptimize(o);
  }
  st.SetItemsProcessed(st.iterations());  // blocks/sec (128 bits each)
  st.SetBytesProcessed(st.iterations() * 16);
}
BENCHMARK(BM_PhiloxBlock);

static void BM_Normal(benchmark::State& st) {
  mcr::PhiloxRng rng(42, 0);
  for (auto _ : st) {
    double z = rng.normal();
    benchmark::DoNotOptimize(z);
  }
  st.SetItemsProcessed(st.iterations());  // normals/sec
}
BENCHMARK(BM_Normal);

static void BM_GbmCallPaths(benchmark::State& st) {
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.20, 1.0};
  const auto n = static_cast<std::uint64_t>(st.range(0));
  for (auto _ : st) {
    auto r = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, n, 42);
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * st.range(0));  // paths/sec
}
BENCHMARK(BM_GbmCallPaths)->Arg(1'000'000);

// ---- multi-asset risk ----

namespace {

// n assets, equicorrelation 0.3 (positive definite for any n), ten-day horizon.
mcr::CorrelatedGbm equicorrelated_model(std::size_t n) {
  std::vector<mcr::Asset> assets;
  mcr::Matrix rho(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    assets.push_back({100.0 + static_cast<double>(i), 0.05, 0.2 + 0.01 * static_cast<double>(i % 10)});
    for (std::size_t j = 0; j < n; ++j) rho(i, j) = i == j ? 1.0 : 0.3;
  }
  return mcr::CorrelatedGbm(std::move(assets), rho, 10.0 / 252.0);
}

}  // namespace

// Paths per second of simulate_pnl for N assets: N normals, an O(N^2) triangular
// product and N exps per path.
static void BM_SimulatePnl(benchmark::State& st) {
  const auto n_assets = static_cast<std::size_t>(st.range(0));
  constexpr std::uint64_t kPaths = 100'000;
  const auto model = equicorrelated_model(n_assets);
  const mcr::Portfolio pf{std::vector<double>(n_assets, 1.0)};
  std::vector<double> pnl(kPaths);
  for (auto _ : st) {
    mcr::simulate_pnl(model, pf, 42, 0, kPaths, pnl);
    benchmark::DoNotOptimize(pnl.data());
    benchmark::ClobberMemory();
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // paths/sec
}
BENCHMARK(BM_SimulatePnl)->Arg(1)->Arg(10)->Arg(50)->Unit(benchmark::kMillisecond);

// simulate_pnl with arg 1 European options per asset (alternating calls and
// puts, strikes 90-110% of spot, three months), on arg 0 assets. Each option
// costs a log, two norm_cdf (each an exp pair and a degree-22 Chebyshev sum)
// and a few products per path.
static void BM_SimulatePnlOptions(benchmark::State& st) {
  const auto n_assets = static_cast<std::size_t>(st.range(0));
  const auto per_asset = static_cast<std::size_t>(st.range(1));
  constexpr std::uint64_t kPaths = 100'000;
  const auto model = equicorrelated_model(n_assets);
  mcr::Portfolio pf{std::vector<double>(n_assets, 1.0), {}, 0.03};
  for (std::size_t k = 0; k < n_assets; ++k)
    for (std::size_t j = 0; j < per_asset; ++j)
      pf.options.push_back({k, j % 2 == 0 ? mcr::OptionKind::call : mcr::OptionKind::put,
                            model.assets()[k].spot * (0.9 + 0.2 * static_cast<double>(j) /
                                                                static_cast<double>(per_asset)),
                            0.25, -1.0});
  std::vector<double> pnl(kPaths);
  for (auto _ : st) {
    mcr::simulate_pnl(model, pf, 42, 0, kPaths, pnl);
    benchmark::DoNotOptimize(pnl.data());
    benchmark::ClobberMemory();
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // paths/sec
}
BENCHMARK(BM_SimulatePnlOptions)->ArgsProduct({{1, 10}, {0, 1, 4}})->Unit(benchmark::kMillisecond);

// VaR + CVaR at 99% over 10M P&L samples (nth_element + sorting the 100k tail).
// The buffer is restored to path order before every iteration, outside the timer.
static void BM_TailRisk(benchmark::State& st) {
  const auto n = static_cast<std::uint64_t>(st.range(0));
  const auto model = equicorrelated_model(1);
  std::vector<double> source(n);
  mcr::simulate_pnl(model, mcr::Portfolio{{1.0}}, 42, 0, n, source);
  std::vector<double> pnl(n);
  for (auto _ : st) {
    st.PauseTiming();
    std::copy(source.begin(), source.end(), pnl.begin());
    st.ResumeTiming();
    auto r = mcr::tail_risk(pnl, 0.99);
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(n));  // samples/sec
}
BENCHMARK(BM_TailRisk)->Arg(10'000'000)->Unit(benchmark::kMillisecond);

// The same VaR + CVaR through tail_risks (pivot from a sample, select over the
// ~1.4% of values below it), single-threaded. Leaves the input untouched, so no
// copy is needed between iterations.
static void BM_TailRisksFiltered(benchmark::State& st) {
  const auto n = static_cast<std::uint64_t>(st.range(0));
  const auto model = equicorrelated_model(1);
  std::vector<double> pnl(n);
  mcr::simulate_pnl(model, mcr::Portfolio{{1.0}}, 42, 0, n, pnl);
  const double conf[] = {0.99};
  for (auto _ : st) {
    auto r = mcr::tail_risks(pnl, conf);
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(n));  // samples/sec
}
BENCHMARK(BM_TailRisksFiltered)->Arg(10'000'000)->Unit(benchmark::kMillisecond);

// ---- variance reduction ----
// Arg 0: method (0 plain, 1 antithetic, 2 control variate, 3 both).
// Arg 1: case (0 ATM call, 1 OTM call K=130, 2 deep OTM call K=160, 3 ITM put K=120).
// Reports the standard error as a counter, so the efficiency gain
// (plain se^2 * time) / (method se^2 * time) can be read off a run.
static void BM_PricerMethod(benchmark::State& st) {
  const mcr::McOptions methods[] = {{false, false}, {true, false}, {false, true}, {true, true}};
  const double strikes[] = {100.0, 130.0, 160.0, 120.0};
  const auto method = methods[st.range(0)];
  const double k = strikes[st.range(1)];
  const mcr::bs::Params p{100.0, k, 0.05, 0.20, 1.0};
  constexpr std::uint64_t kPaths = 1'000'000;
  mcr::McResult r{};
  for (auto _ : st) {
    r = st.range(1) == 3 ? mcr::price_gbm(p, mcr::PutPayoff{k}, kPaths, 42, nullptr, method)
                         : mcr::price_gbm(p, mcr::CallPayoff{k}, kPaths, 42, nullptr, method);
    benchmark::DoNotOptimize(r);
  }
  st.counters["se"] = r.std_error;
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // payoffs/sec
}
BENCHMARK(BM_PricerMethod)->ArgsProduct({{0, 1, 2, 3}, {0, 1, 2, 3}})->Unit(benchmark::kMillisecond);

// Full risk report (simulation, moments, VaR/CVaR at 99%), one thread, 1M P&L
// values: plain (arg 0 = 0) or antithetic pairs (1), for arg 1 assets. With
// equal value counts the VaR error is about the same either way, so the time
// ratio is the antithetic efficiency gain for VaR.
static void BM_RiskAntithetic(benchmark::State& st) {
  const auto n_assets = static_cast<std::size_t>(st.range(1));
  constexpr std::uint64_t kValues = 1'000'000;
  const auto model = equicorrelated_model(n_assets);
  const mcr::Portfolio pf{std::vector<double>(n_assets, 1.0)};
  const double conf[] = {0.99};
  const mcr::RiskOptions opt{st.range(0) == 1};
  for (auto _ : st) {
    auto r = mcr::simulate_risk(model, pf, kValues, 42, conf, nullptr, opt);
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kValues));  // values/sec
}
BENCHMARK(BM_RiskAntithetic)->ArgsProduct({{0, 1}, {1, 10, 50}})->Unit(benchmark::kMillisecond);

// Risk report at 99%, one thread, 1M paths: plain (arg 0 = 0) or importance
// sampled (1), for arg 1 assets. Importance sampling also writes a weight per
// path and brackets the weighted quantile instead of selecting it; the time
// ratio times the variance ratio (README) is its efficiency gain.
static void BM_RiskImportance(benchmark::State& st) {
  const auto n_assets = static_cast<std::size_t>(st.range(1));
  constexpr std::uint64_t kPaths = 1'000'000;
  const auto model = equicorrelated_model(n_assets);
  const mcr::Portfolio pf{std::vector<double>(n_assets, 1.0)};
  const double conf[] = {0.99};
  mcr::RiskOptions opt;
  opt.importance_sampling = st.range(0) == 1;
  for (auto _ : st) {
    auto r = mcr::simulate_risk(model, pf, kPaths, 42, conf, nullptr, opt);
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // paths/sec
}
BENCHMARK(BM_RiskImportance)->ArgsProduct({{0, 1}, {1, 10, 50}})->Unit(benchmark::kMillisecond);

// Importance-sampled risk report at 99.9%, one thread, 1M paths, on a short
// basket of arg 1 uncorrelated assets (vol 60%, one year), where losses come
// from any one asset: single shift (arg 0 = 0) or fitted mixture (1), whose
// time includes its three 16k-path pilot stages.
static void BM_RiskShiftMixture(benchmark::State& st) {
  const auto n_assets = static_cast<std::size_t>(st.range(1));
  constexpr std::uint64_t kPaths = 1'000'000;
  const mcr::CorrelatedGbm model(std::vector<mcr::Asset>(n_assets, {100.0, 0.05, 0.6}),
                                 mcr::Matrix::identity(n_assets), 1.0);
  const mcr::Portfolio pf{std::vector<double>(n_assets, -1.0)};
  const double conf[] = {0.999};
  mcr::RiskOptions opt;
  opt.importance_sampling = true;
  opt.shift_mixture = st.range(0) == 1;
  std::size_t components = 0;
  for (auto _ : st) {
    auto r = mcr::simulate_risk(model, pf, kPaths, 42, conf, nullptr, opt);
    components = r.shift_components;
    benchmark::DoNotOptimize(r);
  }
  st.counters["components"] = static_cast<double>(components);
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // paths/sec
}
BENCHMARK(BM_RiskShiftMixture)->ArgsProduct({{0, 1}, {4, 10, 50}})->Unit(benchmark::kMillisecond);

// ---- threading ----
// Arg = pool size (0 = no pool). Wall-clock time: CPU time of the main thread
// would hide the workers.

namespace {

std::unique_ptr<mcr::ThreadPool> make_pool(std::int64_t threads) {
  if (threads == 0) return nullptr;
  return std::make_unique<mcr::ThreadPool>(static_cast<std::size_t>(threads));
}

void thread_args(benchmark::internal::Benchmark* b) {
  const auto hw = static_cast<std::int64_t>(std::max(1u, std::thread::hardware_concurrency()));
  b->Arg(0);
  for (std::int64_t t = 1; t < hw; t *= 2) b->Arg(t);
  b->Arg(hw);
}

}  // namespace

// 10M paths so even the full pool has ~60 chunks per thread.
static void BM_GbmCallThreads(benchmark::State& st) {
  const mcr::bs::Params p{100.0, 100.0, 0.05, 0.20, 1.0};
  constexpr std::uint64_t kPaths = 10'000'000;
  const auto pool = make_pool(st.range(0));
  for (auto _ : st) {
    auto r = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, kPaths, 42, pool.get());
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // paths/sec
}
BENCHMARK(BM_GbmCallThreads)->Apply(thread_args)->UseRealTime()->Unit(benchmark::kMillisecond);

// Full risk report, 10 assets, 2M paths: parallel simulation + moments, then the
// single-threaded VaR/CVaR selection at 99%.
static void BM_SimulateRiskThreads(benchmark::State& st) {
  constexpr std::uint64_t kPaths = 2'000'000;
  const auto model = equicorrelated_model(10);
  const mcr::Portfolio pf{std::vector<double>(10, 1.0)};
  const double conf[] = {0.99};
  const auto pool = make_pool(st.range(0));
  for (auto _ : st) {
    auto r = mcr::simulate_risk(model, pf, kPaths, 42, conf, pool.get());
    benchmark::DoNotOptimize(r);
  }
  st.SetItemsProcessed(st.iterations() * static_cast<std::int64_t>(kPaths));  // paths/sec
}
BENCHMARK(BM_SimulateRiskThreads)->Apply(thread_args)->UseRealTime()->Unit(benchmark::kMillisecond);
