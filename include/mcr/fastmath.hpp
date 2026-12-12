#pragma once
// Branch-free log, exp, sin/cos(2 pi u) and the normal CDF for the simulation
// kernels.
//
// Why not <cmath>: a call into libm cannot be vectorised, and in the batched
// kernels libm was about two thirds of the time. These functions use only
// +, -, *, /, comparisons, selects and integer bit operations on 64-bit lanes,
// with no calls, tables or branches, so the compiler vectorises the loops that
// call them. The same functions serve the scalar PhiloxRng and the batch
// kernels, so both produce the same bits.
//
// The polynomials and reductions are fdlibm's (Sun Microsystems, 1993, as also
// used by musl and FreeBSD), which keep the error below 1 ulp; the tests check
// them against libm. Integer <-> double conversions use the 2^52 + 2^51 "magic
// number" trick instead of cvt instructions, because SSE2 has no packed
// int64 <-> double conversion.
//
// Floating-point contraction: mcr is compiled with -ffp-contract=off (an
// INTERFACE option of the CMake target) and fuses only where muladd says so.
// With the compiler's default, a * b + c may or may not become an FMA at the
// backend's discretion, separately at each site, so the batch kernels and the
// one-path reference rounded differently for some paths.
//
// CUDA: every function here is __host__ __device__ when nvcc compiles it
// (MCR_HD), so the GPU backend (mcr/cuda.hpp) runs the same expressions. In
// device code muladd is __fma_rn, or __dmul_rn then __dadd_rn, which nvcc
// never contracts, so the GPU rounds exactly as the CPU it is built to match.

#include <bit>
#include <cmath>
#include <algorithm>
#include <cstdint>

#if defined(__CUDACC__)
#define MCR_HD __host__ __device__
#else
#define MCR_HD
#endif

namespace mcr::math {

// a * b + c: fused (one rounding) where the hardware has FMA, two roundings
// where it does not. The choice is made here, the same for every call site.
// Define MCR_NO_FMA to force the unfused form (to test it on FMA hardware).
// MCR_FUSED_MULADD=0 or 1 overrides the detection; the CUDA build sets it to
// what the host compiler detects, since a GPU always has FMA but must round
// like its host.
#if defined(MCR_FUSED_MULADD)
inline constexpr bool kFusedMulAdd = MCR_FUSED_MULADD != 0;
#elif !defined(MCR_NO_FMA) && (defined(__FMA__) || defined(__aarch64__) || defined(_M_ARM64))
inline constexpr bool kFusedMulAdd = true;
#else
inline constexpr bool kFusedMulAdd = false;
#endif

[[nodiscard]] MCR_HD inline double muladd(double a, double b, double c) noexcept {
#if defined(__CUDA_ARCH__)
  if constexpr (kFusedMulAdd) {
    return __fma_rn(a, b, c);
  } else {
    return __dadd_rn(__dmul_rn(a, b), c);
  }
#else
  if constexpr (kFusedMulAdd) {
    return std::fma(a, b, c);
  } else {
    return a * b + c;
  }
#endif
}

namespace detail {

inline constexpr double kMagic = 0x1.8p52;  // 2^52 + 2^51: x + kMagic rounds x to an integer
inline constexpr std::uint64_t kMagicBits = 0x4338000000000000ULL;

[[nodiscard]] constexpr double from_bits(std::uint64_t b) noexcept { return std::bit_cast<double>(b); }
[[nodiscard]] constexpr std::uint64_t to_bits(double x) noexcept { return std::bit_cast<std::uint64_t>(x); }

// 2^k for an integer-valued k in [-1022, 1023], given as a double.
[[nodiscard]] constexpr double pow2(double k) noexcept {
  const std::uint64_t ki = to_bits(k + kMagic) - kMagicBits;  // k as two's complement
  return from_bits((ki + 1023) << 52);
}

}  // namespace detail

// Natural log of a positive, normal, finite x (the kernels give it uniforms in
// [2^-53, 1] and asset prices). Zero, negative, subnormal, infinite and NaN
// inputs give unspecified results.
[[nodiscard]] MCR_HD inline double log(double x) noexcept {
  constexpr double ln2_hi = 6.93147180369123816490e-01;
  constexpr double ln2_lo = 1.90821492927058770002e-10;
  constexpr double Lg1 = 6.666666666666735130e-01;
  constexpr double Lg2 = 3.999999999940941908e-01;
  constexpr double Lg3 = 2.857142874366239149e-01;
  constexpr double Lg4 = 2.222219843214978396e-01;
  constexpr double Lg5 = 1.818357216161805012e-01;
  constexpr double Lg6 = 1.531383769920937332e-01;
  constexpr double Lg7 = 1.479819860511658591e-01;

  // x = 2^k * m with m in [sqrt(2)/2, sqrt(2)).
  const std::uint64_t ix = detail::to_bits(x);
  std::uint64_t hx = (ix >> 32) + (0x3ff00000 - 0x3fe6a09e);
  // k + 1023 sits in hx >> 20 (11 bits); turn it into a double exactly.
  const double dk = detail::from_bits(0x4330000000000000ULL | (hx >> 20)) - (0x1p52 + 1023.0);
  hx = (hx & 0x000fffff) + 0x3fe6a09e;
  const double m = detail::from_bits((hx << 32) | (ix & 0xffffffffULL));

  // log(m) = log(1 + f) = 2s + 2/3 s^3 + ... with s = f / (2 + f).
  const double f = m - 1.0;
  const double hfsq = 0.5 * f * f;
  const double s = f / (2.0 + f);
  const double z = s * s;
  const double w = z * z;
  const double t1 = w * muladd(w, muladd(w, Lg6, Lg4), Lg2);
  const double t2 = z * muladd(w, muladd(w, muladd(w, Lg7, Lg5), Lg3), Lg1);
  const double r = t2 + t1;
  return s * (hfsq + r) + dk * ln2_lo - hfsq + f + dk * ln2_hi;
}

// e^x for any double: overflows to +inf above ~709.78, flushes to +0 below
// ~-745.13, NaN in gives NaN out. Results in the subnormal range are rounded
// once more than normal ones.
[[nodiscard]] MCR_HD inline double exp(double x) noexcept {
  constexpr double ln2_hi = 6.93147180369123816490e-01;
  constexpr double ln2_lo = 1.90821492927058770002e-10;
  constexpr double inv_ln2 = 1.44269504088896338700e+00;
  constexpr double P1 = 1.66666666666666019037e-01;
  constexpr double P2 = -2.77777777770155933842e-03;
  constexpr double P3 = 6.61375632143793436117e-05;
  constexpr double P4 = -1.65339022054652515390e-06;
  constexpr double P5 = 4.13813679705723846039e-08;

  // Outside [-760, 710] the answer is 0 or inf anyway; clamping keeps k small.
  // NaN fails both comparisons and is passed through at the end.
  const double xc = x < -760.0 ? -760.0 : (x > 710.0 ? 710.0 : x);

  // x = k ln2 + r, |r| <= ln2 / 2. kd * ln2_hi is exact (ln2_hi has 32 trailing zeros).
  const double kd = (xc * inv_ln2 + detail::kMagic) - detail::kMagic;
  const double hi = xc - kd * ln2_hi;
  const double lo = kd * ln2_lo;
  const double r = hi - lo;

  const double t = r * r;
  const double c = r - t * muladd(t, muladd(t, muladd(t, muladd(t, P5, P4), P3), P2), P1);
  const double y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);

  // 2^k in two factors so that k in [-1097, 1025] never leaves the normal range
  // of either one: k1 = floor(k / 2), k2 = k - k1.
  const double k1 = ((kd * 0.5 - 0.25) + detail::kMagic) - detail::kMagic;
  const double k2 = kd - k1;
  const double result = y * detail::pow2(k1) * detail::pow2(k2);
  return x == x ? result : x;
}

struct SinCos {
  double sin;
  double cos;
};

// sin(2 pi u) and cos(2 pi u) for u in [0, 1) (any finite u with |u| < 2^50
// works). The reduction is exact: q = round(4u) and r = u - q/4 in [-1/8, 1/8]
// have no rounding error, so only 2 pi r is rounded, once.
[[nodiscard]] MCR_HD inline SinCos sincos_2pi(double u) noexcept {
  constexpr double two_pi = 6.28318530717958647693;
  constexpr double S1 = -1.66666666666666324348e-01;
  constexpr double S2 = 8.33333333332248946124e-03;
  constexpr double S3 = -1.98412698298579493134e-04;
  constexpr double S4 = 2.75573137070700676789e-06;
  constexpr double S5 = -2.50507602534068634195e-08;
  constexpr double S6 = 1.58969099521155010221e-10;
  constexpr double C1 = 4.16666666666666019037e-02;
  constexpr double C2 = -1.38888888888741095749e-03;
  constexpr double C3 = 2.48015872894767294178e-05;
  constexpr double C4 = -2.75573143513906633035e-07;
  constexpr double C5 = 2.08757232129817482790e-09;
  constexpr double C6 = -1.13596475577881948265e-11;

  const double qd = (u * 4.0 + detail::kMagic) - detail::kMagic;
  const double x = (u - qd * 0.25) * two_pi;  // |x| <= pi/4
  const std::uint64_t q = detail::to_bits(qd + detail::kMagic) - detail::kMagicBits;

  const double z = x * x;
  const double v = z * x;
  const double sr = muladd(z, muladd(z, muladd(z, muladd(z, S6, S5), S4), S3), S2);
  const double sin_x = muladd(v, muladd(z, sr, S1), x);

  const double w = z * z;
  const double cr =
      muladd(z, muladd(z, muladd(z, C3, C2), C1), (w * w) * muladd(z, muladd(z, C6, C5), C4));
  const double hz = 0.5 * z;
  const double one_minus_hz = 1.0 - hz;
  const double cos_x = one_minus_hz + (((1.0 - one_minus_hz) - hz) + z * cr);

  // angle = q pi/2 + x: swap for odd q, negate per quadrant.
  const bool odd = (q & 1) != 0;
  const double s = odd ? cos_x : sin_x;
  const double c = odd ? sin_x : cos_x;
  const bool neg_s = (q & 2) != 0;
  const bool neg_c = ((q + 1) & 2) != 0;
  return {neg_s ? -s : s, neg_c ? -c : c};
}

// The standard normal CDF Phi(x), for any double (NaN in, NaN out). With
// a = |x|, Phi(-a) = e^{-a^2/2} erfcx(a / sqrt 2) / 2, erfcx from its Chebyshev
// series, and Phi(x) = 1 - Phi(-a) for x > 0. e^{-a^2/2} is split as
// e^{-h^2/2} e^{-(a - h)(a + h)/2} with h = a rounded down to a multiple of
// 1/16, so h^2 is exact and a^2 is never rounded. Relative error within a few
// ulp for x <= 0 (Phi underflows to 0 below about -38.5), absolute error within
// about 1e-16 above. Branch-free like the rest, so it vectorises.
[[nodiscard]] MCR_HD inline double norm_cdf(double x) noexcept {
  // Chebyshev coefficients of F(t) = (y + k) erfcx(y), y = k (1 + t) / (1 - t),
  // k = 3.5, on t in [-1, 1) (y in [0, inf)), from interpolation at 23
  // Chebyshev points computed with 50-digit mpmath. erfcx(y) = e^{y^2} erfc(y)
  // is smooth and tends to 1 / (y sqrt(pi)), so F is smooth up to t = 1 and
  // degree 22 reaches the rounding floor (Phi(-x) within 7e-16 relative over x
  // in [0, 38]). In the function because CUDA device code cannot read
  // namespace-scope constexpr arrays; static on the host, so it is not built
  // on every call.
#if defined(__CUDA_ARCH__)
  constexpr double kCheb[23] = {
#else
  static constexpr double kCheb[23] = {
#endif
    1.526687770473027, -1.3233576807771161, 0.4717745274649548, -0.13849365251023676,
    0.032897958759694215, -0.006027840106706338, 0.0007450768613394293, -2.808895819172916e-05,
    -1.0543610441854546e-05, 2.1071256103931186e-06, -2.846814837531367e-09,
    -5.4190067551376616e-08, 4.887266822526252e-09, 1.218471686508766e-09,
    -2.233506931233315e-10, -2.865939299168533e-11, 8.51077924670911e-12, 8.020048449715942e-13,
    -3.191846919681988e-13, -2.941501271173505e-14, 1.2176559752138328e-14,
    1.3805928956365805e-15, -4.831009569085978e-16};
  constexpr double kScale = 3.5;
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  const double a = std::min(x < 0.0 ? -x : x, 40.0);  // NaN stays NaN
  const double y = a * kInvSqrt2;
  const double t = (y - kScale) / (y + kScale);
  const double t2 = t + t;
  double b1 = 0.0, b2 = 0.0;
  for (int i = 22; i >= 1; --i) {
    const double b0 = muladd(t2, b1, kCheb[i] - b2);
    b2 = b1;
    b1 = b0;
  }
  const double erfcx = muladd(t, b1, kCheb[0] - b2) / (y + kScale);

  const double v = a * 16.0;  // h = floor(16 a) / 16, exactly, for a <= 40
  double r = (v + detail::kMagic) - detail::kMagic;
  r = r > v ? r - 1.0 : r;
  const double h = r * 0.0625;
  const double e = exp(-0.5 * (h * h)) * exp(-0.5 * ((a - h) * (a + h)));
  const double p = 0.5 * e * erfcx;  // Phi(-a)
  return x > 0.0 ? 1.0 - p : p;
}

}  // namespace mcr::math
