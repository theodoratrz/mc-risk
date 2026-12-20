# What the tests check

The 197 tests in `tests/` (GoogleTest; `ctest --test-dir build` runs them all). Back to the [README](../README.md).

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
