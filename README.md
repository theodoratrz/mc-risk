# mc-risk

A C++20 Monte Carlo engine for Value at Risk and Expected Shortfall (CVaR) of
portfolios of correlated assets, and for option prices, built so that **every
result is a pure function of the inputs and the seed**: the same bits for any
number of threads, either parallel backend (std::thread or OpenMP), any split
across processes, and (since the simulation calls no libm) any CPU, OS and
compiler that agree on FMA. It is header-only, tested against closed forms,
calibrates to price histories, and has a small Python module.

All numbers in this README come from runs on one Apple M4 (4 performance + 6
efficiency cores, macOS 26, Apple Clang 21) unless a line says otherwise,
and every figure and table is generated from the raw output in `bench/results/`.

## Quick start

```sh
cmake -S . -B build && cmake --build build -j   # needs CMake 3.20+ and a C++20 compiler
ctest --test-dir build                          # 197 tests
./build/mcr_risk single examples/fx-book.job    # 10-day VaR/CVaR of an FX book, 10M paths

pip install . && python -m unittest discover -s python/tests   # Python module mcrisk
docker build -t mc-risk . && docker run --rm mc-risk           # builds and tests in Ubuntu
```

Optional: `-DMCR_OPENMP=ON` for the OpenMP backend (on macOS, `brew install
libomp` first). Details in [Build and test](#build-and-test); the C++, command
line and Python interfaces in [Usage](#usage).

## Validation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/convergence-dark.svg">
  <img alt="Relative RMS error against paths on log axes, for the ATM call against Black-Scholes and for one asset's 99% VaR and CVaR against the exact lognormal values; every line falls as 1/sqrt(N), and variance reduction shifts it down" src="docs/img/convergence-light.svg">
</picture>

| Check | Against | Result |
|---|---|---|
| Option price, VaR and CVaR, 1K to 4M paths, 100 runs each | Black-Scholes; exact lognormal VaR and CVaR | error falls as `N^-0.49` to `N^-0.51` (theory `N^-0.5`); no bias beyond 1.6 standard errors at 4M |
| 10-asset VaR, horizons 0.01 to 30 days | delta-normal closed form (its short-horizon limit) | gap shrinks as `sqrt(h)`: 6.3% at 30 days, 0.2% at 0.1 day, noise below |
| Covariance estimator, 100 to 1M rows | known covariance (synthetic data) | RMS error within 8% of Gaussian theory at every length |
| 1 to 10 threads, both backends, 1 to 40 shards | the serial run | identical bits (tests for 1-8 threads; scaling and shard runs for the rest) |
| FX job on Linux, GCC 13 (Docker) and from Python | the macOS / Apple Clang run | identical report, every hex digit |
| Real data: 7 currencies, 5 years of Fed H.10 rates | historical simulation | one-day 99% VaR 73,892 (GBM) against 79,849 (historical); returns fat-tailed, normality rejected |

Details in [Validation against closed forms](#validation-against-closed-forms),
[Covariance recovery](#covariance-recovery) and [Real data: an FX
book](#real-data-an-fx-book).

## Scaling

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling-dark.svg">
  <img alt="Strong scaling on an Apple M4, std::thread pool and OpenMP on top of each other: speedup 3.5-3.7x on the 4 performance cores (87-91% efficiency), 5.0-5.3x on all 10 cores (49-53%)" src="docs/img/scaling-light.svg">
</picture>

Strong scaling of a 10M-path option price and a 2M-path 10-asset risk report:
87-91% parallel efficiency on the 4 performance cores, 5.0-5.3x on all 10
(the other 6 are efficiency cores). The std::thread pool and OpenMP are within
2% of each other and give the same bits. A Slurm script for the same
benchmark is included, untested on a cluster. Details in [Scaling](#scaling-stdthread-pool-and-openmp).

## Features

- **Prices options** on one GBM asset, checked against Black-Scholes, with
  antithetic sampling and a control variate: together 2.6x to 265x less compute
  for the same accuracy, depending on the option.
- **Measures portfolio risk**: correlated multi-asset GBM, P&L of a long/short
  book with European calls and puts on its assets, VaR and CVaR, checked
  against exact values (lognormal closed forms, and quadrature for option
  books). Large runs
  keep only the values near the tail: 100M paths in 27 MB instead of 775 MB,
  with the same bits.
- **Runs fast**: batched, vectorised kernels with its own `log`/`exp`/`sincos`,
  3.3x to 4.5x the single-thread speed of the first version; about 700M
  option paths/s and 100M ten-asset risk paths/s on 10 cores.
- **Samples the tail where it matters**: importance sampling makes VaR at 99.9%
  about 200x cheaper on a 10-asset book (CVaR 770x), and a fitted mixture of
  shifts handles books whose losses come from several directions (short
  baskets, pair trades, short straddles), where one shift cuts the 99.9% VaR
  variance 4x to 11x and the mixture 150x to 300x. On a short straddle one shift is 12% off; the
  mixture places a shift on each side.
- **Reproduces bit for bit**: every result is the same for any thread count,
  and golden tests pin the bits across CPUs and compilers.
- **Splits across processes or machines**: a risk run cut into shards gives the
  same bits as one process; `mcr_risk` runs the shards as worker processes,
  retries those that crash, hang or return a damaged file, and merges them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speedup-dark.svg">
  <img alt="Single-thread throughput against the first version, same machine: step 2 (thread pool) about 1x; step 3 GBM call 3.8x, P&L 1 asset 4.5x, 10 assets 3.8x, 50 assets 3.3x" src="docs/img/speedup-light.svg">
</picture>

## Usage

Header-only (`include/mcr`), C++20. Link the `mcr` CMake target, which also sets
`-ffp-contract=off` (see Design).

```cpp
#include "mcr/gbm.hpp"
#include "mcr/risk.hpp"
#include "mcr/thread_pool.hpp"

mcr::ThreadPool pool(8);

// Price a call with antithetic pairs and a control variate.
const mcr::bs::Params p{100.0, 105.0, 0.03, 0.25, 1.0};  // spot, strike, rate, vol, expiry
const auto call = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, 10'000'000, /*seed=*/42, &pool,
                                 {.antithetic = true, .control_variate = true});

// 10-day VaR and CVaR of a long/short book, importance sampled.
mcr::Matrix rho(2, 2);
rho(0, 0) = rho(1, 1) = 1.0;
rho(0, 1) = rho(1, 0) = 0.6;
const mcr::CorrelatedGbm model({{100.0, 0.07, 0.25}, {80.0, 0.04, 0.35}}, rho, 10.0 / 252.0);
mcr::Portfolio book{{100.0, -50.0}};  // units per asset; negative = short
// Options on the assets, revalued with Black-Scholes at the horizon:
// asset, call or put, strike, expiry in years, contracts (negative = written).
book.options = {{0, mcr::OptionKind::call, 110.0, 0.25, -100.0},
                {1, mcr::OptionKind::put, 75.0, 0.5, 40.0}};
book.rate = 0.03;
const double confidences[] = {0.99, 0.999};
mcr::RiskOptions opt;
opt.importance_sampling = true;  // and opt.shift_mixture = true for short-heavy books
const auto report = mcr::simulate_risk(model, book, 2'000'000, /*seed=*/42, confidences, &pool, opt);
for (const auto& t : report.tails)
  std::printf("%.1f%%: VaR %.2f, CVaR %.2f\n", 100 * t.confidence, t.var, t.cvar);
```

The same seed gives the same bits with any pool size or none.

The same run from the command line, in one process or as shards (the job format
is in `include/mcr/risk_io.hpp`; `examples/ten-assets.job` is one, and
`examples/option-book.job` a short straddle):

```sh
./build/mcr_risk single examples/ten-assets.job
./build/mcr_risk run examples/ten-assets.job --shards 10 --jobs 5   # 5 workers at a time
# or by hand, on any machines running the same build:
./build/mcr_risk shard examples/ten-assets.job --shard 3/10 --out s3.bin   # for each of 0..9
./build/mcr_risk merge examples/ten-assets.job s*.bin
```

All four print the same report, numbers in hex as well as decimal.

**Python.** `pip install .` builds a small module, `mcrisk`, with three
functions: `calibrate_gbm`, `simulate_risk` and `delta_normal_tail_risk`
(arrays in, dicts of arrays out; see `python/README.md`).
[`notebooks/fx_var.ipynb`](notebooks/fx_var.ipynb) uses them on the FX data
below and reproduces the C++ run of `examples/fx-book.job` bit for bit.

```python
import mcrisk
r = mcrisk.simulate_risk(spots=[100.0, 80.0], drifts=[0.07, 0.04], vols=[0.25, 0.35],
                         correlation=[[1, 0.6], [0.6, 1]], horizon=10 / 252,
                         positions=[100.0, -50.0], paths=2_000_000, seed=42,
                         confidences=[0.99, 0.999])
r["var"], r["cvar"]
```

## Design

### Reproducibility

Figures (`docs/img/`) and raw results (`bench/results/`) are generated, not
edited by hand: `bench/run_studies.sh build` reruns the studies and
`python3 docs/plots/make_plots.py` redraws every figure from `bench/results/`.

- **Counter-based RNG** (`mcr/philox.hpp`): Philox4x32-10, implemented from the
  Random123 paper and checked against its reference vectors with `static_assert`.
  Path `i` uses stream `i`, so there is no shared RNG state to synchronise.
- **Box-Muller normals** from 53-bit uniforms (tails reach roughly 8 sigma).
- **Deterministic chunked reduction** (`mcr/parallel.hpp`): paths are cut into
  chunks of 16384, a constant independent of the thread count. Each chunk reduces
  into its own slot and the slots are merged in chunk order on the caller, so
  every floating-point operation and its order is fixed by `n` alone. The serial
  path (no pool) uses the same chunks, so `price_gbm`, `simulate_pnl` and
  `simulate_risk` give the same bits with no pool or a pool of any size. The
  chunked mean differs from one sequential Welford pass only by rounding.
- **Explicit FMA policy**: the library builds with `-ffp-contract=off` and fuses
  exactly where `math::muladd` does (`std::fma` on FMA hardware, `a * b + c`
  otherwise). With the compiler's default, whether `x += a * b` became an FMA was
  up to the backend at each site, and the batch kernel and the one-path reference
  rounded differently on some paths. Since every remaining operation is a
  correctly rounded IEEE one, result bits depend only on that FMA choice; golden
  tests pin them for both settings.
- **Mergeable accumulators** (`mcr/moments.hpp`): Welford with a parallel merge, so
  per-thread chunks can be combined in a fixed order.
- **Sharded runs** (`plan_risk`, `run_risk_shard`, `merge_risk_shards` in
  `mcr/risk.hpp`): everything `simulate_risk` reports is a fold over chunks in
  chunk order, so a run can be cut into shards (contiguous chunk ranges) that
  return per-chunk moments and their tail values, and the merge repeats the
  fold. The plan every shard needs (tail sizes, the pivot or brackets, the
  shift mixture) depends only on the run's inputs, so each process computes it
  for itself. Shard files (`mcr/risk_io.hpp`) carry a checksum and a
  fingerprint of the job, the plan and the FMA setting, so a damaged file, or
  one from another job or a build that rounds differently, is refused rather
  than merged. `mcr_risk run` starts the workers, retries a shard that exits
  badly, times out or returns a bad file, and if a pivot or bracket missed,
  widens the plan and runs the shards again, which is what one process does
  too.

### Speed

- **Batched SoA kernels** (`mcr/gbm.hpp`, `mcr/multi_gbm.hpp`): paths go through
  in batches of 64, one stage at a time across the batch (Philox blocks,
  Box-Muller, `L z`, exp, payoff), so the CPU overlaps independent paths instead
  of waiting on one path's dependency chain, and the compiler vectorises each
  stage. Philox runs in structure-of-arrays form (`philox_blocks`), rounds outside
  and streams inside, which vectorises the 32x32->64 multiplies. A path's values
  are the same as from the one-path-at-a-time `PhiloxRng` / `terminal_prices`
  reference, bit for bit (tested).
- **Own vectorisable math** (`mcr/fastmath.hpp`): branch-free `log`, `exp` and
  `sincos(2 pi u)` using fdlibm's polynomials, with no calls or tables, so loops
  that use them vectorise. `sincos_2pi` reduces exactly (on `u`, before multiplying by
  2 pi), so it is right at multiples of pi where `sin(2 * pi * u)` is not. All
  three are within 1 ulp of libm on the tested ranges (the tests print the worst case). `norm_cdf`, for
  revaluing options, is `Phi(-|x|) = e^(-x^2/2) erfcx(|x|/sqrt 2) / 2`: a
  degree-22 Chebyshev series for `erfcx` on a mapped variable (coefficients
  fitted in high precision), and `e^(-x^2/2)` split in two exps so the square
  is not rounded first. Relative error is under 7e-16 x (1 + x^2) in the lower
  tail until the result goes subnormal (x = -37.5), absolute error under 4e-16
  in the upper half;
  no branches, so the option loop vectorises.
- **Lane-parallel Welford** (`LaneMoments`): value k goes to lane k mod 8 and the
  lanes merge in order, which removes the serial divide chain of a single
  accumulator.
- **Thread pool** (`mcr/thread_pool.hpp`): fixed size, one blocking
  `parallel_for`; the caller works too, tasks are handed out from an atomic
  counter, the first task exception is rethrown on the caller, and a nested call
  runs inline instead of deadlocking. `ThreadPool(n, ThreadPool::Backend::openmp)`
  (built with `MCR_OPENMP`) keeps the same rules on an OpenMP parallel region:
  `num_threads(n)` per region rather than the global setting, so pools of
  different sizes do not interfere; no OpenMP reductions, since every chunk
  still writes its own slot and the slots merge in chunk order; exceptions
  caught inside the region and the first rethrown after it. Results are the
  same bits on both backends (tested).
- **Concept-constrained payoffs** (`mcr::Payoff`) with no virtual calls in the loop.

### Models and risk measures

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
  `tail_risks` uses that: it takes a pivot from a fixed sample just past the
  deepest requested quantile, keeps the values at or below it (in parallel,
  chunk by chunk) and selects over those, about 1.4% of the sample at 99%. Same
  bits as a full selection; if the pivot ever falls short it does the full one.
- **Bounded tail memory** (`RiskOptions::tail_memory`): `simulate_risk` need not
  keep the P&L at all. The sample `tail_risks` reads its pivot from is 1024
  blocks of 64 consecutive paths, so a bounded run simulates those blocks first,
  takes the pivot, then streams the paths chunk by chunk: moments as before, and
  only the values at or below the pivot kept. Those include the m worst values,
  which are all VaR and CVaR depend on, so the bits are the same as a run that
  keeps everything. Importance sampling does the same with its brackets: each
  chunk sums the weight below each bracket and keeps the values inside, merged
  in chunk order exactly as the full pass does. A bounded run is a sharded run
  with one shard (see Reproducibility). If the pivot or a bracket misses, the
  run starts again in full. The default (`automatic`) bounds runs of 4M paths
  and more, where the extra 65536 sample paths cost under 2%.
- **European options in the book** (`Portfolio::options`, `rate`): each option
  is revalued at the horizon with Black-Scholes at the portfolio's rate and its
  asset's own vol, `T - h` years before expiry, in sign form
  `c (S Phi(c d1) - K e^(-r tau) Phi(c d2))` so calls and puts share one
  branch-free expression; an option expiring at the horizon pays its intrinsic
  value. Its P&L is the change from today's value. Everything that does not
  depend on the price (log strike, discounted strike, `sigma sqrt(tau)`) is
  worked out once per run. A book without options runs the linear kernel
  alone, with the same bits as before. The importance-sampling shift uses the
  book's delta at the expected horizon price, and the mixture's design-point
  search starts both ways along each asset with options, since a written
  straddle loses whichever way the asset moves.
- **Exact risk ground truth** (`mcr/risk_analytic.hpp`): lognormal P&L mean and
  covariance, single-asset VaR/CVaR for long and short positions, VaR/CVaR of
  a one-asset book with options (the loss as a function of the normal `Z`,
  priced with libm Black-Scholes; VaR by bisection on the normal mass of the
  intervals where the loss exceeds it, CVaR by Gauss-Legendre quadrature over
  them; it matches the closed form for a book without options to 1e-14), and the
  inverse normal CDF (Wichura AS241, in `mcr/normal.hpp`, with `math::log` so
  the importance-sampling shift is platform-independent).
- **Gaussian (delta-normal) VaR and CVaR** (`gaussian_tail_risk`,
  `delta_normal_tail_risk` in `mcr/risk_analytic.hpp`): `VaR = s z - m` and
  `CVaR = s phi(z) / (1 - alpha) - m` for a normal P&L, and the
  variance-covariance VaR of a linear book (`m = sum w_k mu_k h`,
  `s^2 = w^T Sigma w h`). It is exact for a P&L linear in normal returns; for
  the engine's lognormal prices it is the short-horizon limit, and the engine
  is tested to converge to it.
- **Return series** (`mcr/returns.hpp`): `synthetic_returns` draws rows from
  `N(mu, Sigma)` (row `t` is `mu + L z_t` with `z_t` from Philox stream `t`), so
  tests and studies have data with a known answer and need nothing
  downloaded. `CovarianceAccumulator` is the multivariate Welford update with a
  parallel merge, accumulating the upper triangle so the covariance is exactly
  symmetric; `estimate_covariance` runs it over the fixed chunks, so both are
  bit-identical for any thread count. `calibrate_gbm` turns a price history
  into the engine's inputs: per-asset vol and drift from log returns, the
  correlation matrix, and the last price as spot.

### Variance reduction

- **Variance reduction in the pricer** (`McOptions` in `mcr/gbm.hpp`), either
  or both:
  - *Antithetic*: each Philox stream's normal `z` is used as `z` and `-z`, and
    the pair's mean payoff is one sample. Cancels the part of the payoff that is
    odd in `z`, and halves the random numbers and Box-Muller work per payoff.
  - *Control variate*: the discounted terminal spot, whose expectation is
    exactly `S0`. The coefficient `b = cov / var` comes from the same samples
    through a mergeable covariance accumulator (`CoMoments`), so the estimate is
    still bit-identical for any thread count; the standard error is that of the
    regression residual.
  With neither, results are bit for bit the plain estimator's.
- **Antithetic risk** (`RiskOptions` in `mcr/risk.hpp`,
  `simulate_pnl_antithetic` in `mcr/multi_gbm.hpp`): each path index gives two
  P&L values, from the correlated normals `w = L z` and from `-w`. Rounding to
  nearest is symmetric in sign, so `L(-z) = -(L z)` bit for bit and the partner
  path reuses the random numbers, Box-Muller and correlation product; only the
  exponentials and the portfolio are paid twice. VaR and CVaR are taken over all
  `2n` values. The P&L mean's standard error is computed from the `n` pair means,
  which are independent, while the values within a pair are not.
- **Importance sampling for VaR/CVaR** (`RiskOptions::importance_sampling`;
  `MeanShift`, `loss_shift`, `simulate_pnl_shifted` in `mcr/multi_gbm.hpp`;
  `weighted_tail_risks` in `mcr/risk.hpp`): each path draws `z + theta` instead
  of `z` and carries the likelihood ratio `W = exp(-theta . z - |theta|^2 / 2)`.
  `theta` points against the gradient of the P&L at `z = 0` (so it adapts to
  long and short positions and correlations), with length `Phi^-1(alpha)` of
  the deepest confidence requested: for one asset that centres the paths
  exactly on VaR, for a linear book to first order. The kernel works on
  `w = L z`, so the shift is a precomputed `L theta` added per asset and
  `theta . z` is a dot product with a precomputed `L^-T theta`; the cost per
  path is one exp and 2 multiply-adds per asset. The tail comes from the
  weighted CDF `F(x) = (1/n) sum W_i 1{x_i <= x}`: VaR where it reaches
  `1 - alpha`, CVaR the mean over exactly that much mass. Half the shifted
  paths are in the tail, so instead of a selection, a fixed sample brackets VaR
  (where its own `F` is within 10% of `1 - alpha`), one parallel pass sums the
  weight below the bracket, and only the few percent inside are sorted; if VaR
  is not in the bracket it falls back to the whole sample. The P&L moments are
  left empty: weighted estimates of them are hundreds of times noisier than a
  plain run's.
- **Mixture of shifts** (`RiskOptions::shift_mixture`; `ShiftMixture`,
  `loss_design_points`, `loss_shift_mixture` in `mcr/multi_gbm.hpp`;
  `fit_shift_mixture` in `mcr/risk.hpp`): a short position's P&L is concave in
  `z`, so a short basket loses when any one asset jumps; its loss region has
  several nearest points, and one shift between them reaches none. The mixture
  draws each path's shift from several components (picked from the path's own
  Philox stream, so paths stay pure functions of `(seed, i)`) and weights it by
  the whole mixture density, the balance heuristic of multiple importance
  sampling: `W = 1 / sum_k p_k exp(theta_k . z' - |theta_k|^2 / 2)`. It is
  fitted in three 16k-path pilot stages: the single shift estimates the loss
  level; the loss region's design points at that level (its locally nearest
  points, found by the Hasofer-Lind-Rackwitz-Fiessler iteration from the
  gradient's direction and each position's own loss direction) become the
  components, weighted by their asymptotic tail mass; then two cross-entropy
  updates move each component, along its own direction, to the mean of the
  tail paths it is responsible for, and share the probability by their part of
  the tail. Two safeguards came out of measurements: an unshifted component
  with probability 10% bounds every weight by 10 (without it a 50-asset basket,
  with more loss directions than the 16-component cap, came out biased low),
  and the update is radial because a full 50-dimensional mean from 16k pilot
  paths is mostly noise. The gradient's own design point is always kept, since
  when the cap cuts off many similar directions it covers them all at once. The
  design-point search uses `math::exp`, so mixtures, like everything else, have
  the same bits on every platform.

## Results

Release `-O3`, no `-march=native`, mean of 5 repetitions, on an Apple M4
(4 performance + 6 efficiency cores) with Apple Clang 21, except where a table
says otherwise.
Every figure is drawn by `docs/plots/make_plots.py` from the raw output in
`bench/results/` and nothing else: Google Benchmark JSON for times, and one CSV
row per independent run for the replication studies (`bench/studies.cpp`). The
tables quote what `make_plots.py --summary` derives from the same files.
`bench/run_studies.sh` reruns every study (fixed seeds, about 20 s here) and
redraws the figures.

### Validation against closed forms

The figure is under [Validation](#validation) at the top. 100 independent
runs at each path count from 1,024 to 4M (`study-convergence`),
error relative to the exact value. Every estimator converges at the Monte Carlo
rate: fitted slopes of log error on log paths are -0.49 to -0.51 (theory
-0.5), and at 4M paths the mean error of every estimator is within 1.6
standard errors of zero, so none shows a bias at this resolution.

| Estimate | Exact value | Relative RMS error at 4M paths | Slope |
|---|---|---|---|
| ATM call, plain | Black-Scholes | 6.7e-4 | -0.494 |
| ATM call, antithetic + control variate | Black-Scholes | 1.2e-4 | -0.492 |
| VaR 99%, plain | lognormal closed form | 7.2e-4 | -0.513 |
| CVaR 99%, plain | lognormal closed form | 7.6e-4 | -0.507 |
| VaR 99%, importance sampled | lognormal closed form | 1.2e-4 | -0.509 |
| CVaR 99%, importance sampled | lognormal closed form | 7.2e-5 | -0.495 |

The call is S0 = K = 100, r = 5%, vol 20%, T = 1; the risk book is long 100
units of one asset (vol 30%, drift 8%) over 10 days.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/delta-normal-dark.svg">
  <img alt="Gap between the engine's VaR and the delta-normal closed form against horizon on log axes: it falls like sqrt(h) from 6-9% at 30 days to 0.2-0.3% at 0.1 day, then sits at Monte Carlo noise" src="docs/img/delta-normal-light.svg">
</picture>

For a multi-asset book there is no closed form for the lognormal engine, but
there is one for its short-horizon limit: the delta-normal VaR
(`study-delta-normal`, 10-asset long/short book, 4M paths per horizon). The
engine's 99% VaR is 6.3% below it at 30 days, 1.2% at 1 day and 0.2% at 0.1
day, the `O(sigma sqrt(h))` gap the lognormal's skew predicts, and within
0.11% (Monte Carlo noise) at 0.01 and 0.03 day. Gaussian data has an exact
answer too: on synthetic Gaussian returns the empirical VaR and CVaR match
`gaussian_tail_risk` within 4 standard errors (tested, see below).

### Speed

Single thread:

| Benchmark | step 1 | step 2 (thread pool) | step 3 (batched, SIMD) |
|---|---|---|---|
| Philox4x32-10 block (latency-bound loop) | 6.7 ns | 6.8 ns | 6.9 ns |
| Standard normal (`PhiloxRng::normal`) | 13.0 ns (77M/s) | 13.0 ns (77M/s) | 8.5 ns (122M/s, 1.6x) |
| GBM call, 1M paths | 32.4M paths/s | 30.5M paths/s | 122M paths/s (3.8x) |
| Correlated GBM P&L, 1 asset | 29.1M paths/s | 28.4M paths/s | 130M paths/s (4.5x) |
| Correlated GBM P&L, 10 assets | 5.34M paths/s | 5.32M paths/s | 20.5M paths/s (3.8x) |
| Correlated GBM P&L, 50 assets | 0.97M paths/s | 0.95M paths/s | 3.20M paths/s (3.3x) |
| VaR + CVaR at 99%, 10M samples, full selection | 64 ms | 67 ms | 65 ms |
| VaR + CVaR at 99%, 10M samples, `tail_risks` | | | 7.8 ms (8.5x) |

Each step was built at its own commit and the three ran back to back, so they
share machine, compiler and conditions; the step 3 ratios are against step 1.
Step 2 added the thread pool and left the single-thread kernels alone, so it
runs at step 1's speed (the GBM call about 6% slower). The `tail_risks` row is
from the step 3 run (`step3-simd`), against that run's full selection.

Step 3 came from four changes to the single-asset pricer, in this order:
batches of paths processed stage by stage, so independent paths overlap
instead of waiting on one path's dependency chain; the 8-lane Welford, which
removes the serial divide chain; the library's own `log`, `exp` and `sincos`,
since libm calls blocked vectorisation; and Philox in structure-of-arrays form
over batches of 64, enough streams to hide its 10-round chain. The explicit
`muladd` with contraction off then fixed rounding differences between the
batched and one-path kernels (see Design). The intermediate measurements were
not kept, so only the end points are quoted here. Also tried and dropped:
vector-extension Philox (less portable than the SoA form, and slower at 32
lanes from register spills), register-blocked `L z` (too small a part of a
path to matter), and an arena allocator (allocation did not show in the
profile).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/threads-dark.svg">
  <img alt="Thread scaling: step 3 reaches 699M GBM paths/s and 107M risk paths/s on 10 threads, against 126M and 24M in step 2" src="docs/img/threads-light.svg">
</picture>

Threads (4 performance + 6 efficiency cores, wall-clock time; "none" is the
serial path with no pool):

| Threads | GBM call, 10M paths, step 2 | step 3 | Risk report, 10 assets, 2M paths, 99%, step 2 | step 3 |
|---|---|---|---|---|
| none | 26.9M paths/s | 123M paths/s | 4.63M paths/s (432 ms) | 19.9M paths/s (101 ms) |
| 1 | 28.5M | 123M (1.0x) | 4.77M | 19.7M (1.0x) |
| 2 | 50.6M | 241M (2.0x) | 9.86M | 38.9M (2.0x) |
| 4 | 81.7M | 443M (3.6x) | 18.0M | 70.5M (3.6x) |
| 8 | 134M | 640M (5.2x) | 21.8M | 96.1M (4.9x) |
| 10 | 126M | 699M (5.7x) | 24.2M | 107M (5.4x) |

Scaling flattens past four threads because the remaining cores are efficiency
cores. In step 2 the risk report's serial part (zero-filling the 16 MB P&L
buffer and a full `nth_element`) held it to 5.2x; step 3 leaves the buffer
uninitialised for the workers to fill and filters the tail in parallel.

### Scaling: std::thread pool and OpenMP

The figure is under [Scaling](#scaling) at the top. Strong scaling, fixed
work: the GBM call over 10M paths and the 10-asset risk
report over 2M paths, 1 to 10 threads, median of 10 runs each, speedup over
the serial path with no pool (`bench/run_scaling.sh`, raw times in
`bench/results/apple-m4-scaling.csv`). Apple M4 (4 performance + 6 efficiency
cores), macOS 26.5, Apple Clang 21 with Homebrew libomp, at commit 2f1f7c1;
the machine was not idle (1-minute load 3.3 from other applications before
the run).

| Threads | GBM call, pool | GBM call, OpenMP | Risk report, pool | Risk report, OpenMP |
|---|---|---|---|---|
| 1 | 0.98x (98%) | 0.99x (99%) | 1.00x (100%) | 1.00x (100%) |
| 2 | 1.92x (96%) | 1.92x (96%) | 1.93x (96%) | 1.93x (97%) |
| 4 | 3.65x (91%) | 3.65x (91%) | 3.48x (87%) | 3.48x (87%) |
| 8 | 4.98x (62%) | 4.96x (62%) | 4.60x (58%) | 4.53x (57%) |
| 10 | 5.24x (52%) | 5.29x (53%) | 5.03x (50%) | 4.94x (49%) |

Speedup (parallel efficiency = speedup / threads). The two backends are within
2% of each other at every count: both hand the same fixed chunks to threads
dynamically, and the work per chunk dominates. Efficiency holds at 87-91% up to
four threads and falls after, because threads 5 to 10 land on efficiency
cores, not because the work stops dividing. Every run printed the same result
bits, whatever the backend or thread count.

**On a cluster.** `bench/slurm/scaling.sbatch` builds with OpenMP, runs the
tests on the node and then the same benchmark up to `--cpus-per-task` threads
with `OMP_PROC_BIND=close OMP_PLACES=cores`. It is untested on a cluster:
there are no cluster results here.

### Variance reduction in the pricer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pricer-variance-reduction-dark.svg">
  <img alt="Pricer efficiency gains: antithetic, control variate and both, for four options; both reaches 45x at the money and 265x for the in-the-money put" src="docs/img/pricer-variance-reduction-light.svg">
</picture>

1M payoffs per run, one thread. Efficiency gain =
(plain variance x plain time) / (method variance x method time): how much less
compute the same accuracy needs. S0 = 100, r = 5%, vol = 20%, T = 1.

| Option | Antithetic | Control variate | Both |
|---|---|---|---|
| ATM call | 3.3x (variance 2.0x, speed 1.65x) | 6.6x (6.9x, 0.96x) | 45x (28x, 1.59x) |
| OTM call, K = 130 | 1.8x (1.07x, 1.65x) | 1.6x (1.7x, 0.96x) | 21x (13x, 1.59x) |
| Deep OTM call, K = 160 | 1.6x (0.98x, 1.58x) | 1.1x (1.1x, 0.96x) | 2.6x (1.65x, 1.60x) |
| ITM put, K = 120 | 22x (13x, 1.67x) | 6.6x (6.8x, 0.97x) | 265x (164x, 1.62x) |

Antithetic pays mostly through speed when the payoff is far from linear in `z`
(OTM calls), and through variance when it is nearly linear (the ITM put). The
two together do far better than their product: the antithetic pair removes the
odd part of the payoff, and what is left is mostly explained by the even part
of the terminal spot, which is exactly the control. Deep out of the money,
little of the payoff is explained by either, and importance sampling would be
the tool.

### Antithetic risk

1M P&L values per run, one thread, 99% VaR/CVaR:

| Assets | Plain | Antithetic | Speed |
|---|---|---|---|
| 1 | 9.25 ms | 6.70 ms | 1.38x |
| 10 | 50.4 ms | 34.9 ms | 1.44x |
| 50 | 317 ms | 202 ms | 1.57x |

Over 400 runs of 20k values (`study-antithetic`), the standard deviation of
the P&L mean shrinks 23x (one asset, 10 days) and 28x (10 assets, 10 days):
over a short horizon the P&L is nearly linear in `z`, and the pair cancels the
linear part. Over one year at 60% vol it shrinks only 1.6x. The spread of VaR
and CVaR at 99% changes by -2% to +4%, within noise: the tail is one-sided, and the partner of a tail loss is almost
never in the tail, so the pairing tells the quantile little. For VaR the gain is
the speed alone; importance sampling is the tool there.

### Importance sampling for VaR and CVaR

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/importance-sampling-dark.svg">
  <img alt="Variance reduction from importance sampling on a 10-asset book: VaR 10x at 95% to 1810x at 99.99%, CVaR 31x to 6080x" src="docs/img/importance-sampling-light.svg">
</picture>

Time, one thread, 1M paths, 99%:

| Assets | Plain | Importance sampled | Time ratio |
|---|---|---|---|
| 1 | 9.15 ms | 17.8 ms | 0.51x |
| 10 | 50.2 ms | 60.3 ms | 0.83x |
| 50 | 315 ms | 336 ms | 0.94x |

The extra time is the weighted tail (about 8 ms per 1M paths: sorting the
65k-value sample that brackets VaR, the split pass and the bracket's sort), a
fixed cost that matters only when paths are cheap. Spread of 200 runs of 20k
paths each (`study-importance`), plain over importance sampled, as a variance ratio, and the
efficiency gain (variance ratio x time ratio) in brackets. Long 100 units of one
asset (vol 30%), and a 10-asset book long 7 and short 3 (vols 15% to 42%,
correlation 0.3), both over 10 days:

| Confidence | 1 asset, VaR | 1 asset, CVaR | 10 assets, VaR | 10 assets, CVaR |
|---|---|---|---|---|
| 95% | 8.1x (4.1x) | 30x (16x) | 10x (8.4x) | 31x (26x) |
| 99% | 34x (18x) | 136x (70x) | 43x (36x) | 150x (125x) |
| 99.9% | 262x (134x) | 1160x (593x) | 236x (196x) | 928x (773x) |
| 99.99% | 3260x (1670x) | 11300x (5800x) | 1810x (1510x) | 6080x (5060x) |

Each ratio is uncertain by about 15% at 95% to 99.9% (200 runs); at 99.99% the
plain runs see 2 tail paths each, so their spread is itself noisy. The gain grows with the
confidence because plain sampling sees only `n (1 - alpha)` tail paths, 2 of
20k at 99.99%, while the shifted run puts about half its paths there. CVaR
gains more than VaR: it averages over all of them. The importance-sampled
means agree with the exact values to within their error at every level; plain
sampling at 99.99% is biased (2018 +- 8 against an exact 1981.7) as well as
noisy.
Each run here uses the shift for its own confidence; one report at several
confidences uses the deepest one's, which costs the shallower ones some of
their gain.

### Mixture of shifts

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/z-space-dark.svg">
  <img alt="Paths of three schemes on a two-asset short basket: plain sampling puts none in the loss region, the single shift 597 worth 65 evenly weighted paths, the mixture 729 worth 279" src="docs/img/z-space-light.svg">
</picture>

An illustration, simulated in numpy by `make_plots.py` (seed 7), not by the
engine: each panel draws 1,500 paths for a book short two uncorrelated assets over a
year, with the loss region beyond the 99.9% VaR (567.5, the mixture study's
mean) shaded. Plain sampling puts no
paths there. The single shift aims between the two ways this book loses (either
asset jumping), so its paths in the region carry very uneven weights and are
worth only 65 evenly weighted ones. The mixture centres a component on each
(and one where both move), and its tail paths are worth 279.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/shift-mixture-dark.svg">
  <img alt="Single shift against mixture of shifts at 99.9%: short baskets of 2, 4 and 10 go from 4x-11x to 153x-262x, the pair trade from 7x to 304x; short 50 and long 4 change little" src="docs/img/shift-mixture-light.svg">
</picture>

Shift mixture against the single shift, over one year: short baskets of
uncorrelated assets (vol 60%, one unit short each), a pair trade (long one,
short another, correlation 0.9, vol 40%) and a long basket for contrast.
Variance ratio against plain sampling over 200 runs of 20k paths
(`study-mixture`), and the mixture's components (including the defensive one):

| Book | Components | 99% VaR, single / mixture | 99.9% VaR, single / mixture | 99.9% CVaR, single / mixture |
|---|---|---|---|---|
| Short 2 | 4 | 6x / 37x | 11x / 262x | 25x / 1340x |
| Short 4 | 6 | 3x / 18x | 5x / 217x | 6x / 839x |
| Short 10 | 12 | 4x / 5x | 4x / 153x | 6x / 516x |
| Short 50 | 18 | 8x / 7x | 8x / 12x | 9x / 18x |
| Pair | 2 | 5x / 34x | 7x / 304x | 14x / 1470x |
| Long 4 | 2 | 28x / 22x | 177x / 147x | 662x / 524x |

Time for 1M paths at 99.9%, one thread, including the pilot fit and the
mixture weights (each component's density at every path, so the cost
grows with components x assets):

| Short basket | Single shift | Mixture | Mixture efficiency over single at 99.9%, VaR / CVaR |
|---|---|---|---|
| 4 assets | 28.9 ms | 54.3 ms | 25x / 72x |
| 10 assets | 59.5 ms | 111 ms | 20x / 43x |
| 50 assets | 332 ms | 523 ms | 1.0x / 1.2x |

The mixture is for books with a few loss directions. At 99% on the 10-asset
basket the tail is one broad region rather than separate ones, and no Gaussian
shift fits it well. With 50 symmetric directions the 16-component cap covers
a third of them. On long books one shift already fits, and the mixture only
adds its cost. So it is an option, not the default.

### Real data: an FX book

The engine calibrated to real prices, offline. `data/fx/` holds daily
exchange rates of seven currencies against the U.S. dollar (EUR, GBP, JPY,
CHF, CAD, AUD, SEK; 1 December 2021 to 30 November 2026, 1,249 dates) from the
Federal Reserve Board's H.10 release. Source: Board of Governors of the Federal
Reserve System (US), *H.10 Foreign Exchange Rates*,
https://www.federalreserve.gov/releases/h10/, fetched 17 December 2026; public
domain per the Board's website disclaimer, which also gives no warranty of
accuracy. The snapshot is committed with its SHA-256
(`d80b6983...221424a7`, checked by the tests), so nothing is downloaded;
`data/fx/fetch_h10.py` rebuilds it but may stop working after March 2027,
when the Board retires its data download packages (`data/fx/README.md`).
This is an FX book, not equities: a U.S. investor long USD 1M of each currency.

```sh
./build/mcr_calibrate data/fx/h10_daily_2021-12-01_2026-11-30.csv \
    --per-usd JPY,CHF,CAD,SEK --job examples/fx-book.job   # report on stdout
./build/mcr_risk single examples/fx-book.job               # 10-day VaR/CVaR, 10M paths
```

`mcr_calibrate` estimates vols and correlations from the daily log returns
with `calibrate_gbm` and writes the job; the drift is set to zero because five
years pin it down only to about +-3% to +-5% a year (one standard error).
Annualised vols come out at 6.0% (CAD) to 11.3% (SEK), correlations at 0.31
(JPY-CAD) to 0.82 (EUR-SEK). Output in
`bench/results/apple-m4-fx-calibration.txt` and `apple-m4-fx-book-risk.txt`.

**The model's normality assumption does not hold for these returns.** Every
currency's daily log returns reject normality by Jarque-Bera (p below 1e-19),
with excess kurtosis 1.2 (SEK) to 4.0 (JPY), and more large moves than a
normal gives:

| | EUR | GBP | JPY | CHF | CAD | AUD | SEK | normal |
|---|---|---|---|---|---|---|---|---|
| Excess kurtosis | 1.46 | 3.14 | 3.98 | 3.41 | 1.69 | 3.34 | 1.16 | 0 |
| Days beyond 3 s.d. (of 1,248) | 14 | 17 | 25 | 16 | 10 | 9 | 12 | 3.4 |
| Days beyond 4 s.d. | 1 | 6 | 5 | 3 | 2 | 2 | 3 | 0.08 |

One-day VaR / CVaR of the book in USD, three ways:

| Confidence | Engine, calibrated GBM (4M paths) | Delta-normal | Historical simulation (same returns) |
|---|---|---|---|
| 95% | 52,306 / 65,519 | 52,419 / 65,735 | 50,660 / 66,815 (63 worst days) |
| 99% | 73,892 / 84,488 | 74,137 / 84,936 | 79,849 / 88,611 (13 worst days) |

At 95% the three agree within 4% (VaR) and 2% (CVaR). At 99% historical
simulation gives an 8% higher VaR and 5% higher CVaR than the GBM model,
consistent with the fat tails above; it rests on the 13 worst days of five
years, so that gap is itself uncertain, and nothing here backtests either
model. The 10-day job gives VaR 231,228 at 99% and 304,810 at 99.9%
(10M paths), under the same GBM assumptions. The same job run in the Docker
image (GCC 13 on Linux, arm64) prints a report identical to the last hex digit
(`bench/results/docker-gcc13-arm64-fx-book-risk.txt`), as does the Python
module (`notebooks/fx_var.ipynb`).

### Covariance recovery

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/covariance-dark.svg">
  <img alt="Covariance estimator error against observations on log axes: the relative Frobenius error falls from 0.19 at 100 rows to 0.0017 at 1M, on the theoretical 1/sqrt(T) line" src="docs/img/covariance-light.svg">
</picture>

Five synthetic assets (daily vols 1% to 3%, correlations -0.2 to 0.7), 50
independent series at each length (`study-covariance`). The median relative
Frobenius error `||S - Sigma|| / ||Sigma||` falls from 0.19 at 100 rows to
0.0017 at 1M, and its RMS over the 50 series is within 8% of the Gaussian
theory `sqrt(sum_ij (Sigma_ij^2 + Sigma_ii Sigma_jj) / (T - 1)) / ||Sigma||` at
every length. The largest correlation error follows the same `1/sqrt(T)` line:
0.046 at 1,000 rows (about four years of daily data), 0.0016 at 1M.

### Tail memory

Peak resident memory and wall time of one `simulate_risk` call
(`bench/tail_memory.cpp`), 10-asset book, VaR and CVaR at 99% and 99.9%,
10 threads, best of 3. VaR and CVaR are the same bits in both modes.

| Run | Paths | Full: peak, time | Bounded: peak, time | Values kept |
|---|---|---|---|---|
| plain | 10M | 80 MB, 98 ms | 5.5 MB, 92 ms | 132k (1.3%) |
| antithetic | 10M | 80 MB, 67 ms | 7.4 MB, 64 ms | 138k (1.4%) |
| importance sampling | 10M | 175 MB, 141 ms | 25 MB, 140 ms | 504k (5.0%) |
| plain | 100M | 775 MB, 0.99 s | 27 MB, 0.93 s | 1.31M (1.3%) |
| antithetic | 100M | 775 MB, 0.67 s | 29 MB, 0.64 s | 1.33M (1.3%) |
| importance sampling | 100M | 1.70 GB, 1.51 s | 180 MB, 1.39 s | 4.92M (4.9%) |
| plain | 1B | 8 GB (not run) | 233 MB, 9.6 s | 13.5M (1.3%) |
| importance sampling | 1B | 16 GB (not run) | 1.35 GB, 14.8 s | 50.0M (5.0%) |

Bounded runs measured as fast or slightly faster: the 65536 extra sample paths
cost less than paging in the full buffer does. What is kept is still a fixed fraction of the
paths: the deepest tail plus a margin (1.25x the tail plus 64 sample values),
so about 1.3% at 99%. Importance sampling keeps more, because the shift
crowds paths around VaR, which is where its brackets are. A run's memory is
therefore about 30x smaller (10x with importance sampling), not independent of
the path count. Shards spread the simulation over processes or machines, but
the merge still gathers every kept value.

### Sharded runs

`mcr_risk` on `examples/ten-assets.job`, 100M paths, VaR and CVaR at 99% and
99.9%, wall time, best of 3. Every run printed the single-process report.

| Run | One process | 1 shard | 4 shards, 1 worker x 10 threads | 10 shards, 2 x 5 | 10 shards, 10 x 1 | 40 shards, 10 x 1 | Shard files |
|---|---|---|---|---|---|---|---|
| plain | 0.91 s | 0.97 s | 0.99 s | 0.96 s | 0.95 s | 0.99 s | 10 MB |
| importance sampling | 1.35 s | 1.82 s | 1.84 s | 1.65 s | 1.58 s | 1.54 s | 77 MB |

Sharding costs 4-9% on a plain run: process start, every worker computing
the plan for itself (65536 sample paths), and writing and reading the shard
files. Importance sampling keeps 5% of the values, as (value, weight) pairs,
so its shard files are 7.5x larger and the round trip through them costs
14-36%; more workers hide part of that. Within one machine, threads are
cheaper than shards. Shards are there for fault isolation and for spreading
a run over machines.

### Options

Each option adds about 20 ns per path (a log and two `norm_cdf`), one thread:

| Assets | No options | 1 option per asset | 4 options per asset |
|---|---|---|---|
| 1 | 135M paths/s | 36M paths/s | 11.4M paths/s |
| 10 | 21.2M paths/s | 4.0M paths/s | 1.2M paths/s |

A short straddle (`examples/option-book.job`: 100 calls and 130 puts written
at the money, three months, vol 30%, 10 days) loses whichever way the stock
moves. RMS error over 200
runs of 100k paths against the exact values, and time per run (the mixture's
includes its pilot fit):

| Confidence | Plain | Single shift | Mixture | Mixture efficiency over plain, VaR / CVaR |
|---|---|---|---|---|
| 99% VaR | 0.91% | 17.8% | 0.15% | 13x / 62x |
| 99.9% VaR | 1.67% | 11.8% | 0.10% | 100x / 470x |
| time per run | 5.2 ms | 8.4 ms | 14.5 ms | |

The single shift follows the book's delta to one side and almost never samples
the other, so it misses half of the tail and is worse than plain sampling.
The mixture finds a design point on each side and puts a component on each.

Raw output, in `bench/results/`: `apple-m4-*.{txt,json}` for the M4
(`same-session-step1` to `step3` for the single-thread table, `step2-threads`,
`step3-simd`, `step4-variance-reduction`, `step4-risk-antithetic`,
`step4-risk-importance`, `step4-risk-shift-mixture`, `step5-tail-memory`,
`step6-shards` and `step7-options`), plus the study CSVs, the scaling CSV and
the FX outputs; `docker-gcc13-arm64-fx-book-risk.txt` is the FX job in the
Docker image. `apple-a18-pro-*` are early runs on another machine, kept for the record but
not quoted here.

## Build and test

Needs CMake 3.20+ and a C++20 compiler (GCC 12+, Clang 15+ or Apple Clang 15+).
The first configure downloads GoogleTest and Google Benchmark. The commands
use CMake's default generator (Make); add `-G Ninja` to any configure line if
you have Ninja.

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build          # or ./build/mcr_tests
./build/mcr_cli                 # prices an ATM call/put, prints MC vs Black-Scholes
./build/mcr_bench
./build/mcr_tail_memory bounded plain 100000000   # peak memory of one risk run
./build/mcr_risk run examples/ten-assets.job --shards 10   # sharded risk run
# sanitizers
cmake -S . -B build-asan -DMCR_SANITIZE=ON -DMCR_BUILD_BENCH=OFF
cmake -S . -B build-tsan -DMCR_TSAN=ON -DMCR_BUILD_BENCH=OFF
# the unfused muladd path on FMA hardware (what baseline x86-64 runs)
cmake -S . -B build-nofma -DCMAKE_CXX_FLAGS=-DMCR_NO_FMA -DMCR_BUILD_BENCH=OFF
# the OpenMP backend of the thread pool (see below)
cmake -S . -B build-omp -DMCR_OPENMP=ON
```

**OpenMP.** `-DMCR_OPENMP=ON` adds `ThreadPool::Backend::openmp`. GCC and
Clang on Linux need nothing else. Apple Clang has no OpenMP runtime: run
`brew install libomp` once, and CMake finds it (`brew --prefix libomp`).

ASan built by Apple Clang 17 hangs at startup on macOS 26 (in the runtime, before
`main`), so the ASan runs happen on Linux. TSan works on macOS (Apple Clang 21). TSan
covers the std::thread backend only: OpenMP runtimes as packaged (Homebrew
libomp, libgomp) are not built for TSan, which then reports false races
across the region's closing barrier.
CI builds and tests with GCC and Clang in Release, under ASan+UBSan and under
TSan, plus GCC with `-march=native` for the FMA path on x86 and GCC and
Clang with the OpenMP backend, and builds the Python module with `pip install .` and runs its tests
(`.github/workflows/ci.yml`).

The Python module: `pip install .` (scikit-build-core runs this CMake with
`MCR_PYTHON=ON`; add `-C cmake.define.MCR_OPENMP=ON` for the OpenMP backend),
then `python -m unittest discover -s python/tests`. Configuring with `-DMCR_PYTHON=ON` by hand needs pybind11 installed and
puts the module in `python/mcrisk/`.

**Install.** `cmake --install build --prefix <dir>` installs the headers, the
tools (`mcr_risk`, `mcr_calibrate`, `mcr_cli`) and a CMake package, so another
project can use the library with

```cmake
find_package(mcr 0.1 REQUIRED)   # with -DCMAKE_PREFIX_PATH=<dir>
target_link_libraries(my_app PRIVATE mcr::mcr)
```

`examples/consumer/` is such a project; CI installs and builds it in every
Release job. An install with `MCR_OPENMP=ON` makes `find_package(mcr)` look
for OpenMP too (on Apple Clang, in Homebrew's libomp).

**Docker.** `docker build -t mc-risk .` builds the library in Ubuntu 24.04
with GCC, runs the full test suite (the build fails if a test does), and
leaves an image with the installed library, the tools, a compiler and CMake:
`docker run --rm mc-risk` runs `mcr_cli`, and the examples and the FX data
are in `/usr/local/share/mcr`. `--build-arg OPENMP=ON` adds the OpenMP
backend.

Regenerating the figures needs matplotlib (`python3 -m pip install matplotlib
numpy`, ideally in a virtual environment), then `python3 docs/plots/make_plots.py`,
which reads only `bench/results/`. To rerun the studies as well:
`bench/run_studies.sh build`.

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
- Thread pool: every task runs exactly once for 0 to 100003 tasks and 1 to 8
  threads; reuse over 2000 calls; exceptions rethrown and the pool still usable;
  nested calls; two threads submitting at once
- `price_gbm`, `simulate_pnl` and `simulate_risk` (moments, VaR, CVaR) are
  bit-identical with no pool and with 1, 2, 3, 4 and 8 threads, at path counts
  on and around chunk boundaries; all of the above is TSan-clean
- Batch kernels match the one-path reference bit for bit (1 to 13 assets, odd
  and even); `philox_blocks` matches `philox_block`; `LaneMoments` is independent
  of how values are split into calls
- `log`, `exp` and `sincos_2pi` within 2 ulp of libm over 2M points each (1 ulp
  observed), exact at quadrant points, correct at overflow, underflow,
  subnormals, infinities and NaN; `log` over 2^-1000 to 2^1000; `norm_cdf`
  within 1.5e-15 of high-precision values from -37.5 to 3, within the bounds
  above of libm's over 2M points, symmetric, and right at 0, the subnormal
  tail, infinities and NaN
- `tail_risks` equals `tail_risk` bit for bit: small and large samples, heavy
  ties, a pivot forced too low, with and without a pool
- Variance reduction: every method within 4 SE of Black-Scholes (ATM, OTM call,
  ITM put); over 400 independent runs the spread of prices matches the reported
  standard error to within 15% and averages to Black-Scholes; a payoff equal to
  the control gives `S0` with zero error; bit-identical across thread counts;
  the default options leave the plain estimator untouched
- Antithetic risk: the first value of each pair is the plain path's bit for bit
  and the second is the path from `-L z`; one asset gives the exact down move;
  VaR and CVaR within tolerance of the lognormal closed forms; over 300 runs the
  mean's spread shrinks as expected, the tail's does not, and the reported mean
  SE is honest; odd counts and short buffers are rejected; bit-identical across
  thread counts
- Importance sampling: shifted paths and weights match a one-path reference;
  a zero shift gives the plain paths bit for bit with weights of exactly 1;
  `loss_shift` has the requested length and points down the P&L gradient;
  `E[W] = 1` and `E[W P&L]` is the exact mean, within 4 SE; the weighted tail
  matches a hand-computed example and a full sort (with and without a pool, and
  when an adversarial sample makes the bracket miss); unit weights give
  `tail_risk`'s VaR bit for bit; one asset long and short at 99% to 99.99%
  within 0.4% of the closed form; a 10-asset book matches a 16M-path plain run;
  over 200 runs the VaR spread is >8x and the CVaR spread >15x smaller than
  plain, around the exact values; bit-identical across thread counts
- Shift mixture: probabilities normalise and component picks follow them; a
  one-component mixture is the single shift bit for bit; every path matches the
  one-path reference for one component with the balance-heuristic weight, and
  components are drawn in proportion; `E[W] = 1` and `E[W P&L]` is exact within
  4 SE; one asset's only design point is exactly `-+Phi^-1(alpha)` at the exact
  VaR; a short basket has one design point per asset, mirror images on the
  loss surface; the defensive component bounds weights by 10; a 4-asset short
  basket matches a 16M-path plain run; over 100 runs the mixture's VaR spread
  is >4x smaller than the single shift's; bit-identical across thread counts
- Bounded tail memory gives the same report bits as a full run (moments, mean
  SE, VaR, CVaR) for plain, antithetic, importance-sampled and mixture runs,
  with and without a pool; it keeps 5-8% of the values for a 5% tail; it falls
  back to keeping everything below 65536 paths, for a tail over a quarter of
  the values and with no confidences; `automatic` bounds from 4M paths on
- Sharded runs: merged shards equal one `simulate_risk` call bit for bit for
  plain, antithetic, importance-sampled, mixture and option-book runs, for 1, 2, 7 and one
  shard per chunk, given to the merge in shuffled order, with runs below the
  sample size, without confidences and with wide tails; a pivot or bracket
  forced to miss reports exactly the confidences it missed, and the widened
  rerun gives the one-process (or whole-sample) answer; the plan is the same
  with a pool; gaps, overlaps, duplicates and malformed shards are refused;
  shard ranges tile the run with sizes within one chunk
- Shard files and jobs: files round-trip bit for bit; every truncation and
  flipped bits across the file are caught; a file for another job or plan is
  refused; the fingerprint changes with the seed, one ulp of a position, the
  rate, an option's kind and a widened plan; jobs write and read back exactly
  (including options and values with no short decimal form); comments, hex
  floats and defaults; malformed jobs and options rejected
- Options: today's value matches `bs::call` and `bs::put` to 1e-13 across
  strikes and expiries; put-call parity; delta against a central difference;
  intrinsic value at the horizon and at zero vol; the batch kernel matches the
  one-path `portfolio_pnl` bit for bit on a three-asset book with calls, puts
  and an option expiring at the horizon; an empty option list and any rate
  leave a linear book's bits unchanged; bit-identical across thread counts,
  plain and mixture; the option-book ground truth equals the lognormal closed
  form without options; VaR and CVaR of a long call, a short put, a 1:1 and a
  put-heavy short straddle and a covered call match the exact values (4M plain
  paths, 1-2%; 400k mixture paths at 99.9% and 99.99%, 2%); the put-heavy
  straddle has a design point on each side at the exact roots of the loss;
  over 60 runs the mixture's VaR error is >10x smaller than the single
  shift's; `loss_shift` follows the delta's sign; bad strikes, expiries before
  the horizon, missing assets, NaN quantities and rates are rejected
- `mcr_risk`: sharded runs print the single-process report for all five kinds
  of run (including options); a worker that crashes, hangs past the timeout, or writes a truncated
  or corrupted file (twice) is retried and the report is unchanged; a shard
  that keeps failing ends the run with an error; shards run by hand merge in
  any order; a missing shard or one from another job is refused
- OpenMP backend (in an `MCR_OPENMP` build): every task runs exactly once for
  1 to 8 threads; pools of 2 and 6 used in turn each stay within their own
  size; the first exception is rethrown and the pool is reused; nested calls
  from either backend into either backend run inline on the calling thread;
  `price_gbm` (plain, and antithetic with a control variate) and
  `simulate_risk` (plain and importance-sampled VaR, CVaR and moments) give the
  same bits as the std::thread pool and as no pool, for 1, 2, 3, 4 and 8
  threads. Without `MCR_OPENMP`, asking for the backend throws an error that
  names the CMake option
- Golden values: price, P&L moments, VaR and CVaR bits (plain,
  importance-sampled at 99.9%, a shift mixture on a short basket, and a book
  with calls, puts and a straddle, plain and mixture) recorded
  on ARM64 for both FMA settings,
  checked on x86-64 in CI
- `norm_inv` round-trips through `norm_cdf` to 1e-12 relative tail mass, from
  p = 1e-300 to 1 - 1e-10
- Delta-normal: `gaussian_tail_risk` matches the standard normal's quantiles
  and tail means to 1e-13, shifts with the mean and scales with the sd; the
  one-asset and two-asset cases equal the hand formulas; books with options
  are refused. The engine's VaR on a 10-asset long/short book (4M paths)
  converges to it as the horizon shrinks: the gap falls more than 2.5x for
  each tenfold cut in `h` (3.9% at 10 days, 1.2% at 1 day, 0.2% at 0.1 day)
  and is within 0.5% at 0.01 day
- Return series: the covariance accumulator matches a two-pass computation and
  is exactly symmetric, and a merge matches sequential adds; synthetic returns
  are bit-identical with no pool and 1, 2, 3 and 8 threads, and a shorter
  series is a prefix of a longer one; at 200k rows every covariance entry is
  within 4.5 of its sampling standard deviations,
  `sqrt((Sigma_ij^2 + Sigma_ii Sigma_jj) / (T - 1))`, of the truth; the
  relative Frobenius error times `sqrt(T)` stays within 0.4 to 1.8 of its
  expected value from 1k to 1M rows; a linear book on 2M Gaussian rows has
  VaR and CVaR within 4 standard errors of `gaussian_tail_risk` at 95%, 99%
  and 99.9%; `calibrate_gbm` recovers vols, drifts and correlations of a
  simulated GBM within 4 standard errors, and its output is a valid model

## Known limitations

- Bounded tail memory still grows with the path count, as a fraction of it
  (about 1.3% of the values at 99%, 5% with importance sampling): 233 MB for
  1e9 plain paths. Below 4M paths runs keep everything by default (8 bytes per
  path, 16 with importance sampling).
- Sharded runs need the same build everywhere (the fingerprint refuses others)
  and a little-endian machine. `mcr_risk run` starts workers on the local
  machine only (POSIX); on several machines, run `mcr_risk shard` on each and
  collect the files for `mcr_risk merge`. The merge holds every shard's kept
  values, as the single process does.
- The pool wakes every worker for every `parallel_for`, however few tasks there
  are; idle workers show up as condition-variable waits in profiles.
- The multi-asset model computes a sine it throws away when the asset count is
  odd, and the last batch of a range computes up to 63 paths nobody asked for
  (fixed trip counts vectorise better; it is under 0.4% of a 16384-path chunk).
- `simulate_pnl` allocates one SoA price buffer per call (per chunk, with a
  pool); it does not show in profiles.
- Importance sampling sorts its 65k-value bracketing sample on one thread.
- Options are European, on one asset each, revalued with Black-Scholes at the
  asset's own constant vol and one flat rate: no smile, no vol or rate
  scenarios, no early exercise, no dividends. The exact ground truth covers
  one-asset books only.
- Importance sampling with a single shift is unreliable for books that lose
  both ways (a short straddle: 12% off at 99.9%); use the mixture. The
  mixture drops a loss direction worth under about 1% of the tail (the
  design points' mass cut), so a direction just under that cut is reached
  only by the defensive component, which costs variance but not bias.
- A shift mixture has at most 16 shifted components, and every path evaluates
  all of them: books with many equally likely loss directions (a large short
  basket) get little from it. Shifts change only the mean, not the covariance,
  so a broad tail region (a 10-asset short basket at 99%) is fitted poorly.

## Licence and citation

MIT licence (`LICENSE`). To cite mc-risk, use the metadata in `CITATION.cff`
(GitHub's "Cite this repository" button reads it).

## Roadmap

1. Multi-asset correlated GBM (Cholesky), portfolio P&L, VaR and CVaR: done
2. Thread pool with deterministic chunked reduction (TSan clean): done
3. SoA layout, SIMD pass, profile-guided speedups: done (arena allocator
   measured and dropped: allocation does not show in profiles)
4. Variance reduction (antithetic, control variates, importance sampling with a
   single shift or a fitted mixture) with measured gains: done
5. Memory-bounded VaR/CVaR: done (a pivot or brackets from simulated sample
   blocks, then one streaming pass that keeps only the tail; same bits)
6. Shard runner: done (plan, shards over chunk ranges, merge in chunk order;
   worker processes with retry; the same bits as one process)
7. Options in the portfolio: done (European calls and puts revalued with
   Black-Scholes at the horizon, own `norm_cdf`, exact ground truth for
   one-asset option books; the mixture handles short straddles)
8. Validation and packaging: done (studies against closed forms, delta-normal
   VaR, covariance estimation and calibration, an OpenMP backend with a
   scaling study, a real-data FX example, Python bindings, install rules,
   Dockerfile, citation file)
9. Optional: CUDA backend (needs an NVIDIA machine to build and test)
