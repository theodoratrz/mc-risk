#include <cstdint>
#include <cstdlib>
#include <cstdio>

#include "mcr/black_scholes.hpp"
#include "mcr/gbm.hpp"

int main(int argc, char** argv) {
  // usage: mcr_cli [spot strike rate vol expiry paths seed]
  mcr::bs::Params p{100.0, 100.0, 0.05, 0.20, 1.0};
  std::uint64_t paths = 1'000'000;
  std::uint64_t seed = 42;
  if (argc == 8) {
    p = {std::atof(argv[1]), std::atof(argv[2]), std::atof(argv[3]), std::atof(argv[4]),
         std::atof(argv[5])};
    paths = std::strtoull(argv[6], nullptr, 10);
    seed = std::strtoull(argv[7], nullptr, 10);
  } else if (argc != 1) {
    std::fprintf(stderr, "usage: %s [spot strike rate vol expiry paths seed]\n", argv[0]);
    return 2;
  }

  const auto call = mcr::price_gbm(p, mcr::CallPayoff{p.strike}, paths, seed);
  const auto put = mcr::price_gbm(p, mcr::PutPayoff{p.strike}, paths, seed);
  const double bs_call = mcr::bs::call(p);
  const double bs_put = mcr::bs::put(p);

  std::printf("paths=%llu seed=%llu\n", static_cast<unsigned long long>(paths),
              static_cast<unsigned long long>(seed));
  std::printf("call: MC %.5f +/- %.5f   BS %.5f   z=%.2f\n", call.price, call.std_error, bs_call,
              (call.price - bs_call) / call.std_error);
  std::printf("put : MC %.5f +/- %.5f   BS %.5f   z=%.2f\n", put.price, put.std_error, bs_put,
              (put.price - bs_put) / put.std_error);
  return 0;
}
