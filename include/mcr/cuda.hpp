#pragma once
// CUDA backend: the risk simulation on an NVIDIA GPU, with the same bits as the
// CPU.
//
// Built with -DMCR_CUDA=ON (needs nvcc); link the mcr_cuda target. This header
// itself needs no CUDA: everything here is compiled by the host compiler, and
// the kernels live in src/cuda/mcr_cuda.cu.
//
// Same bits: one GPU thread runs one path (or antithetic pair) through the same
// functions the CPU batch kernels use (philox_block, box_muller_*, the
// correlation sum, gbm_step, option_value, all __host__ __device__ via MCR_HD),
// in the same order. Every operation is a correctly rounded IEEE one: the
// kernels are compiled with -fmad=false, so nvcc fuses nothing on its own, and
// muladd fuses exactly when the host's does. The constants the kernels read
// (Cholesky factor, drift and vol terms, option terms, shift tables) are made
// here, by the CPU code, so they are the CPU's bits too. Per-chunk moments run
// as eight Welford lanes per chunk, as LaneMoments does, and the values kept
// for the tail are written in chunk and path order. So run_risk_shard here
// returns exactly the RiskShard the CPU's run_risk_shard returns, and
// merge_risk_shards folds GPU and CPU shards alike.
//
// Double precision runs at full rate on data-centre GPUs (A100, H100) and at
// 1/32 to 1/64 of single precision on consumer ones.

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mcr/fastmath.hpp"
#include "mcr/gbm.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"

namespace mcr::cuda {

struct GpuOptions {
  int device = 0;
  // Chunks simulated per kernel launch: the device holds their values (8 bytes
  // a path, 16 with antithetic pairs or importance sampling, plus as much
  // again for the values kept). Any value gives the same bits.
  std::uint64_t slab_chunks = 256;
};

// Whether a CUDA device can be used (a driver and at least one device).
[[nodiscard]] bool available() noexcept;

// Name of device `device`, for reports. Throws std::runtime_error without one.
[[nodiscard]] std::string device_name(int device = 0);

// Most assets a GPU path can hold (its normals live in thread-local arrays).
inline constexpr std::size_t kMaxAssets = 128;

namespace detail {

// What the kernels read, made on the host by the CPU code.
struct Book {
  std::size_t assets = 0;
  std::vector<double> chol;  // lower triangle by rows: L(k, i) at k (k + 1) / 2 + i
  std::vector<double> spot, drift_term, vol_term, quantity;
  std::vector<mcr::detail::OptionTerms> options;
};

// The shifts of an importance-sampled run: none, one MeanShift, or a mixture.
struct Shifts {
  std::size_t components = 0;  // 0: unshifted
  std::vector<double> shift, tilt;  // one component
  double half_norm_sq = 0.0;
  std::vector<double> cumulative, log_prob_minus_half, shift_table, eta_table;  // several
};

enum class Kind : unsigned { plain, antithetic, shifted };

[[nodiscard]] inline Book make_book(const CorrelatedGbm& model, const Portfolio& pf) {
  if (model.size() > kMaxAssets)
    throw std::invalid_argument("mcr::cuda: at most 128 assets");
  Book b;
  b.assets = model.size();
  const Matrix& l = model.cholesky_factor();
  for (std::size_t k = 0; k < b.assets; ++k)
    for (std::size_t i = 0; i <= k; ++i) b.chol.push_back(l(k, i));
  for (const Asset& a : model.assets()) {
    b.spot.push_back(a.spot);
    b.drift_term.push_back(gbm_drift_term(a.drift, a.vol, model.horizon()));
    b.vol_term.push_back(gbm_vol_term(a.vol, model.horizon()));
  }
  const mcr::detail::PnlTerms terms(model, pf);
  b.quantity = terms.quantity;
  b.options = terms.options;
  return b;
}

[[nodiscard]] inline Shifts make_shifts(const ShiftMixture& mix) {
  Shifts s;
  s.components = mix.size();
  if (mix.size() == 1) {
    const MeanShift& c = mix.components()[0];
    s.shift = c.shift;
    s.tilt = c.tilt;
    s.half_norm_sq = c.half_norm_sq;
  } else if (mix.size() > 1) {
    s.cumulative = mix.cumulative();
    for (std::size_t k = 0; k < mix.size(); ++k)
      s.log_prob_minus_half.push_back(mix.log_prob_minus_half(k));
    s.shift_table = mix.shift_table();
    s.eta_table = mix.eta_table();
  }
  return s;
}

// In src/cuda/mcr_cuda.cu. `fused` is the caller's math::kFusedMulAdd: they
// throw std::runtime_error if the kernels were built to round otherwise.
//
// Units [first, last) (paths, or pairs with antithetic): pnl gets one value
// per path (two per pair), weight one per path when shifted.
void simulate(const Book& book, const Shifts& shifts, Kind kind, std::uint64_t seed,
              std::uint64_t first, std::uint64_t last, double* pnl, double* weight,
              const GpuOptions& opt, bool fused);
[[nodiscard]] RiskShard run_shard(const Book& book, const Shifts& shifts, const RiskPlan& plan,
                                  ChunkRange range, const GpuOptions& opt, bool fused);

}  // namespace detail

// What mcr::simulate_pnl computes, on the GPU: the same bits.
inline void simulate_pnl(const CorrelatedGbm& model, const Portfolio& pf, std::uint64_t seed,
                         std::uint64_t first, std::uint64_t last, std::span<double> out,
                         const GpuOptions& opt = {}) {
  mcr::detail::check_pnl_args(model, pf, first, last, out.size(), 1, "cuda::simulate_pnl");
  detail::simulate(detail::make_book(model, pf), {}, detail::Kind::plain, seed, first, last,
                   out.data(), nullptr, opt, math::kFusedMulAdd);
}

// What mcr::simulate_pnl_antithetic computes, on the GPU.
inline void simulate_pnl_antithetic(const CorrelatedGbm& model, const Portfolio& pf,
                                    std::uint64_t seed, std::uint64_t first, std::uint64_t last,
                                    std::span<double> out, const GpuOptions& opt = {}) {
  mcr::detail::check_pnl_args(model, pf, first, last, out.size(), 2,
                              "cuda::simulate_pnl_antithetic");
  detail::simulate(detail::make_book(model, pf), {}, detail::Kind::antithetic, seed, first, last,
                   out.data(), nullptr, opt, math::kFusedMulAdd);
}

// What mcr::simulate_pnl_shifted computes for a mixture (one component: the
// single shift), on the GPU.
inline void simulate_pnl_shifted(const CorrelatedGbm& model, const Portfolio& pf,
                                 const ShiftMixture& mix, std::uint64_t seed, std::uint64_t first,
                                 std::uint64_t last, std::span<double> pnl,
                                 std::span<double> weight, const GpuOptions& opt = {}) {
  mcr::detail::check_pnl_args(model, pf, first, last, pnl.size(), 1, "cuda::simulate_pnl_shifted");
  if (weight.size() != pnl.size())
    throw std::invalid_argument("cuda::simulate_pnl_shifted: weight size does not match P&L size");
  if (mix.size() == 0) throw std::invalid_argument("cuda::simulate_pnl_shifted: empty mixture");
  if (mix.components()[0].shift.size() != model.size())
    throw std::invalid_argument("cuda::simulate_pnl_shifted: shift size does not match model");
  detail::simulate(detail::make_book(model, pf), detail::make_shifts(mix), detail::Kind::shifted,
                   seed, first, last, pnl.data(), weight.data(), opt, math::kFusedMulAdd);
}

// What mcr::run_risk_shard returns, simulated on the GPU.
[[nodiscard]] inline RiskShard run_risk_shard(const CorrelatedGbm& model, const Portfolio& pf,
                                              const RiskPlan& plan, ChunkRange range,
                                              const GpuOptions& opt = {}) {
  if (range.first > range.last || range.last > plan.chunks)
    throw std::invalid_argument("cuda::run_risk_shard: chunk range outside the run");
  mcr::detail::check_portfolio(model, pf, "cuda::run_risk_shard");
  const detail::Shifts shifts =
      plan.importance_sampling ? detail::make_shifts(plan.mix) : detail::Shifts{};
  return detail::run_shard(detail::make_book(model, pf), shifts, plan, range, opt,
                           math::kFusedMulAdd);
}

// mcr::simulate_risk with the simulation on the GPU: the plan (sample blocks,
// any mixture fit) on the CPU, on `pool` if given, then every chunk on the GPU
// and the merge on the CPU. The same report as simulate_risk (VaR, CVaR and
// moments to the bit); tail_values_kept counts the values the GPU sent back,
// as in a bounded run. If a pivot or bracket misses, the plan is widened and
// the chunks run again, which gives simulate_risk's answer too.
[[nodiscard]] inline RiskReport simulate_risk(const CorrelatedGbm& model, const Portfolio& pf,
                                              std::uint64_t n_paths, std::uint64_t seed,
                                              std::span<const double> confidences,
                                              ThreadPool* pool = nullptr,
                                              const RiskOptions& ropt = {},
                                              const GpuOptions& opt = {}) {
  RiskPlan plan = plan_risk(model, pf, n_paths, seed, confidences, pool, ropt);
  for (;;) {
    std::vector<RiskShard> shards;
    shards.push_back(run_risk_shard(model, pf, plan, {0, plan.chunks}, opt));
    RiskMerge merged = merge_risk_shards(plan, std::move(shards));
    if (merged.missed.empty()) return std::move(merged.report);
    widen_plan(plan, merged.missed);
  }
}

}  // namespace mcr::cuda
