#include <benchmark/benchmark.h>

#include <cstdint>

#include "mcr/gbm.hpp"
#include "mcr/philox.hpp"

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
