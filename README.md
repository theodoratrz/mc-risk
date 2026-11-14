# mc-risk

A C++20 Monte Carlo engine for pricing and portfolio risk, built around one
design rule: **every result is a pure function of `(seed, path index)`**, so it is
bit-reproducible regardless of thread count or scheduling.

Status: early. Single-threaded. A single-asset GBM pricer validated against
Black-Scholes, and correlated multi-asset GBM with portfolio VaR and CVaR
validated against exact lognormal closed forms. Threading, SIMD and variance
reduction are next (see roadmap).

## Design

- **Counter-based RNG** (`mcr/philox.hpp`): Philox4x32-10, implemented from the
  Random123 paper and checked against its reference vectors with `static_assert`.
  Path `i` uses stream `i`, so there is no shared RNG state to synchronise.
- **Box-Muller normals** from 53-bit uniforms (tails reach roughly 8 sigma).
- **Mergeable accumulators** (`mcr/moments.hpp`): Welford with a parallel merge, so
  per-thread chunks can be combined in a fixed order.
- **Concept-constrained payoffs** (`mcr::Payoff`) with no virtual calls in the loop.
- **Closed-form Black-Scholes** (`mcr/black_scholes.hpp`) as ground truth.
- **Correlated multi-asset GBM** (`mcr/multi_gbm.hpp`): Cholesky factor of the
  correlation matrix (`mcr/linalg.hpp`), one exact step to the horizon, `L z`
  applied in place. Inputs are validated (unit diagonal, |rho| <= 1, positive
  definite). The GBM step is shared with the single-asset pricer, so a one-asset
  model reproduces its paths bit for bit.
- **VaR and CVaR** (`mcr/risk.hpp`) as positive losses. The tail is the
  m = ceil(n(1 - alpha)) worst paths, with m computed so that decimal confidences
  are not off by one (`1e6 * (1 - 0.99)` is 10000.00000000001 in double). The
  result depends only on the multiset of P&L values (exact order statistic plus
  a sorted tail sum), so it is bit-identical however the samples are ordered.
- **Exact risk ground truth** (`mcr/risk_analytic.hpp`): lognormal P&L mean and
  covariance, single-asset VaR/CVaR for long and short positions, and the
  inverse normal CDF (Wichura AS241).

## Build and test

```sh
cmake -S . -B build -G Ninja
cmake --build build
./build/mcr_tests
./build/mcr_cli                 # prices an ATM call/put, prints MC vs Black-Scholes
./build/mcr_bench
# sanitizers
cmake -S . -B build-asan -G Ninja -DMCR_SANITIZE=ON -DMCR_BUILD_BENCH=OFF
```

ASan built by Apple Clang 17 hangs at startup on macOS 26 (in the runtime, before
`main`), so the sanitizer runs happen on Linux: CI builds and tests with GCC and
Clang in Release and under ASan+UBSan (`.github/workflows/ci.yml`).

## What the tests check

- Philox known-answer vectors; determinism; streams independent of evaluation order
- Normal sample mean/variance/skew/kurtosis and cross-stream correlation
- MC price within 4 standard errors of Black-Scholes (ATM and OTM, calls and puts)
- Standard error shrinks as 1/sqrt(N)
- Moments merge equals sequential accumulation
- Cholesky reconstructs `L Lᵀ = A` to 1e-12; rejects asymmetric, indefinite,
  rank-deficient and NaN input
- Correlated log-returns reproduce the target correlation (4 SE); a one-asset
  model matches the single-asset pricer bit for bit; chunked P&L runs are
  bit-identical to one run
- P&L mean and variance match the exact lognormal `qᵀCq` (4 SE, with the variance
  SE from the sample fourth moment); the exact variance tends to the delta-normal
  `wᵀΣw·h` at rate O(h)
- Single-asset VaR and CVaR, long and short, at 95/99/99.9%, within 4 SE of the
  closed form; at a one-year 60%-vol horizon the delta-normal VaR is more than
  25% off, so the check can tell lognormal from normal
- `tail_size` agrees with exact integer arithmetic for 8 confidence levels and
  n up to 1e10; `tail_risk` is bit-identical under shuffling and repeated calls
- `norm_inv` round-trips through `norm_cdf` to 1e-12 relative tail mass, from
  p = 1e-300 to 1 - 1e-10

## Benchmarks (single thread, Release `-O3`, no `-march=native`, mean of 5 repetitions)

| Benchmark | Apple A18 Pro (Mac17,5), Apple Clang 17 | 2-vCPU cloud VM, GCC 13 |
|---|---|---|
| Philox4x32-10 block | 7.0 ns (144M blocks/s) | ~13 ns (~76M blocks/s) |
| Standard normal | 14.9 ns (68M/s) | ~31 ns (~32M/s) |
| GBM call, 1M paths | 27.6M paths/s | ~13.6M paths/s |
| Correlated GBM P&L, 1 asset | 18.0M paths/s | not run |
| Correlated GBM P&L, 10 assets | 4.09M paths/s | not run |
| Correlated GBM P&L, 50 assets | 0.74M paths/s | not run |
| VaR + CVaR at 99%, 10M samples | 73 ms (137M samples/s) | not run |

Raw output: `bench/results/apple-a18-pro-*.{txt,json}` (the A18 Pro column is
`apple-a18-pro-step1-risk`; `apple-a18-pro-baseline` is the earlier run of the
first three rows, within 5% of it). These are the "before" numbers for the
optimisation work: a baseline to beat, not a result.

## Known inefficiencies (deliberate, to be fixed with measurements)

- Each path constructs a fresh RNG. The single-asset pricer uses only one of the
  two Box-Muller outputs; the multi-asset model uses both but discards the spare
  when the asset count is odd.
- `std::log/sin/cos/exp` per path; no vectorisation yet.
- Multi-asset: `L z` is a scalar O(N²) loop per path, and `simulate_pnl`
  allocates one price buffer per call. With one asset it runs at 18.0M paths/s
  against 27.6M for the single-asset pricer on the same machine: the generic
  per-asset loops cost about 20 ns per path.
- VaR/CVaR keeps every P&L sample (8 bytes per path) and runs `nth_element`
  over all of them.
- Single-threaded.

## Roadmap

1. Multi-asset correlated GBM (Cholesky), portfolio P&L, VaR and CVaR
2. Thread pool with deterministic chunked reduction (TSan clean)
3. Arena allocator, SoA layout, SIMD pass, profile-guided speedups
4. Variance reduction (antithetic, control variates) with measured gains
5. Optional: CUDA backend, distributed shard runner with retry
