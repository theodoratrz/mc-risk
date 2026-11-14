# mc-risk

A C++20 Monte Carlo engine for pricing and portfolio risk, built around one
design rule: **every result is a pure function of `(seed, path index)`**, so it is
bit-reproducible regardless of thread count or scheduling.

Status: early. Single-threaded single-asset GBM pricer, validated against
Black-Scholes. Multi-asset portfolio VaR/CVaR, threading, SIMD and a distributed
runner are next (see roadmap).

## Design

- **Counter-based RNG** (`mcr/philox.hpp`): Philox4x32-10, implemented from the
  Random123 paper and checked against its reference vectors with `static_assert`.
  Path `i` uses stream `i`, so there is no shared RNG state to synchronise.
- **Box-Muller normals** from 53-bit uniforms (tails reach roughly 8 sigma).
- **Mergeable accumulators** (`mcr/moments.hpp`): Welford with a parallel merge, so
  per-thread chunks can be combined in a fixed order.
- **Concept-constrained payoffs** (`mcr::Payoff`) with no virtual calls in the loop.
- **Closed-form Black-Scholes** (`mcr/black_scholes.hpp`) as ground truth.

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

## What the tests check

- Philox known-answer vectors; determinism; streams independent of evaluation order
- Normal sample mean/variance/skew/kurtosis and cross-stream correlation
- MC price within 4 standard errors of Black-Scholes (ATM and OTM, calls and puts)
- Standard error shrinks as 1/sqrt(N)
- Moments merge equals sequential accumulation

## Baseline numbers (single thread, 2-vCPU cloud VM, `-O2`, no `-march=native`)

| Benchmark | Result |
|---|---|
| Philox4x32-10 block | ~13 ns (~76M blocks/s) |
| Standard normal | ~31 ns (~32M/s) |
| GBM call, 1M paths | ~13.6M paths/s |

These are the "before" numbers. Treat them as a baseline to beat, not as a result.

## Known inefficiencies (deliberate, to be fixed with measurements)

- Each path constructs a fresh RNG and uses only one of the two Box-Muller outputs.
- `std::log/sin/cos/exp` per path; no vectorisation yet.
- Single-threaded.

## Roadmap

1. Multi-asset correlated GBM (Cholesky), portfolio P&L, VaR and CVaR
2. Thread pool with deterministic chunked reduction (TSan clean)
3. Arena allocator, SoA layout, SIMD pass, profile-guided speedups
4. Variance reduction (antithetic, control variates) with measured gains
5. Optional: CUDA backend, distributed shard runner with retry
