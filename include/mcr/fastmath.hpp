#pragma once
// Floating-point policy for the simulation kernels.
//
// mcr is compiled with -ffp-contract=off (an INTERFACE option of the CMake
// target) and fuses a multiply-add only where muladd says so. With the
// compiler's default, a * b + c may or may not become an FMA at the backend's
// discretion, separately at each site, so two code paths meant to round alike
// (the single-asset pricer and a one-asset correlated model share gbm_step,
// for instance) were bit-identical only by luck.

#include <cmath>

namespace mcr::math {

// a * b + c: fused (one rounding) where the hardware has FMA, two roundings
// where it does not. The choice is made here, the same for every call site.
// Define MCR_NO_FMA to force the unfused form (to test it on FMA hardware).
#if !defined(MCR_NO_FMA) && (defined(__FMA__) || defined(__aarch64__) || defined(_M_ARM64))
inline constexpr bool kFusedMulAdd = true;
#else
inline constexpr bool kFusedMulAdd = false;
#endif

[[nodiscard]] inline double muladd(double a, double b, double c) noexcept {
  if constexpr (kFusedMulAdd) {
    return std::fma(a, b, c);
  } else {
    return a * b + c;
  }
}

}  // namespace mcr::math
