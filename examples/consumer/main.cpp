// Prices a call with mc-risk found through find_package(mcr) and checks it
// against Black-Scholes; exits non-zero if they disagree.
#include <cmath>
#include <cstdio>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"
#include "mcr/thread_pool.hpp"

int main() {
  mcr::ThreadPool pool(0);
  const mcr::bs::Params p{100.0, 105.0, 0.03, 0.25, 1.0};  // spot, strike, rate, vol, expiry
  const auto mc = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, 1'000'000, 42, &pool);
  const double exact = mcr::bs::call(p);
  std::printf("Monte Carlo %.4f +- %.4f, Black-Scholes %.4f\n", mc.price, mc.std_error, exact);
  return std::abs(mc.price - exact) < 4.0 * mc.std_error ? 0 : 1;
}
