#pragma once
// The CUDA backend's kernels and driver (see mcr/cuda.hpp), written once over
// an executor so the same code runs two ways:
//
//   CudaExec  (src/cuda/mcr_cuda.cu)  device memory; each(n, f) launches f as a
//                                     kernel over n threads.
//   HostExec  (below)                 host memory; each(n, f) is a loop. The CPU
//                                     tests run the GPU code this way against
//                                     the CPU engine, so everything but the
//                                     CUDA runtime calls is checked on any
//                                     machine.
//
// Kernel bodies are MCR_HD lambdas (__host__ __device__ under nvcc, which
// needs --extended-lambda) and call only MCR_HD or constexpr functions.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/cuda.hpp"
#include "mcr/fastmath.hpp"
#include "mcr/gbm.hpp"
#include "mcr/moments.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/parallel.hpp"
#include "mcr/philox.hpp"
#include "mcr/risk.hpp"

namespace mcr::cuda::engine {

using mcr::detail::OptionTerms;
using mcr::detail::WeightedValue;
using detail::Book;
using detail::Kind;
using detail::Shifts;

inline constexpr unsigned kLanes = 8;
static_assert(LaneMoments::kLanes == kLanes);

// What a kernel reads: pointers into executor memory, passed by value.
struct KernelBook {
  unsigned assets = 0;
  unsigned options = 0;
  unsigned components = 0;
  const double* chol = nullptr;  // L(k, i) at k (k + 1) / 2 + i
  const double* spot = nullptr;
  const double* drift = nullptr;
  const double* vol = nullptr;
  const double* quantity = nullptr;
  const OptionTerms* option = nullptr;
  // One shift.
  const double* shift = nullptr;
  const double* tilt = nullptr;
  double half_norm_sq = 0.0;
  // A mixture.
  const double* cumulative = nullptr;
  const double* log_prob_minus_half = nullptr;
  const double* shift_table = nullptr;
  const double* eta_table = nullptr;
};

// ------------------------------------------------------------------ one path

// w = L z for one path, z from blocks 0, 1, ... of its Philox stream: block b
// gives z_{2b} (cosine) and z_{2b+1} (sine), as correlated_normals_batch and
// PhiloxRng::normal do. Then L z in place, last row first, each row summed
// from 0.0 over i = 0..k in order.
MCR_HD inline void correlated_normals(const KernelBook& b, std::uint64_t seed,
                                      std::uint64_t path, double* w) {
  for (unsigned k = 0; k < b.assets; k += 2) {
    const Block128 blk = philox_block(seed, path, k / 2);
    const double r = box_muller_radius(to_unit_open0(blk.lo));
    const math::SinCos a = box_muller_angle(to_unit(blk.hi));
    w[k] = r * a.cos;
    if (k + 1 < b.assets) w[k + 1] = r * a.sin;
  }
  for (unsigned k = b.assets; k-- > 0;) {
    const double* row = b.chol + k * (k + 1) / 2;
    double x = 0.0;
    for (unsigned i = 0; i <= k; ++i) x = math::muladd(row[i], w[i], x);
    w[k] = x;
  }
}

// The P&L of the path with correlated normals w (or -w): batch_pnl's sums, in
// its order. An option's asset price is computed again rather than stored;
// gbm_step gives the same bits each time.
MCR_HD inline double path_pnl(const KernelBook& b, const double* w, bool negate) {
  double pnl = 0.0;
  for (unsigned k = 0; k < b.assets; ++k) {
    const double s = gbm_step(b.spot[k], b.drift[k], b.vol[k], negate ? -w[k] : w[k]);
    pnl = math::muladd(b.quantity[k], s - b.spot[k], pnl);
  }
  for (unsigned i = 0; i < b.options; ++i) {
    const OptionTerms& o = b.option[i];
    const auto k = static_cast<unsigned>(o.asset);
    const double s = gbm_step(b.spot[k], b.drift[k], b.vol[k], negate ? -w[k] : w[k]);
    const double v =
        o.intrinsic ? mcr::detail::intrinsic_value(o, s) : mcr::detail::option_value(o, s);
    pnl = math::muladd(o.quantity, v - o.value0, pnl);
  }
  return pnl;
}

// One shift (simulate_pnl_shifted with a MeanShift): log W = -|theta|^2 / 2 +
// sum_k tilt_k w_k, then w += L theta. Returns W.
MCR_HD inline double one_shift(const KernelBook& b, double* w) {
  double log_w = -b.half_norm_sq;
  for (unsigned k = 0; k < b.assets; ++k) {
    log_w = math::muladd(b.tilt[k], w[k], log_w);
    w[k] += b.shift[k];
  }
  return math::exp(log_w);
}

// A mixture (mixture_batch): the component from block (assets + 1) / 2 of the
// path's stream, its shift added, then the balance-heuristic weight
// W = exp(-(top + log sum_c exp(a_c - top))), a_c = log p_c - |theta_c|^2 / 2
// + eta_c . w'. Returns W.
MCR_HD inline double mixture_shift(const KernelBook& b, std::uint64_t seed, std::uint64_t path,
                                   double* w) {
  const unsigned na = b.assets;
  const double u = to_unit(philox_block(seed, path, (na + 1) / 2).lo);
  unsigned comp = 0;
  for (unsigned k = 0; k + 1 < b.components; ++k) comp += u >= b.cumulative[k];
  for (unsigned k = 0; k < na; ++k) w[k] += b.shift_table[comp * na + k];
  double a[ShiftMixture::kMaxComponents];
  double top = 0.0;  // a[0], then max(top, a[c]) for c = 1, 2, ... as mixture_batch takes it
  for (unsigned c = 0; c < b.components; ++c) {
    double ac = b.log_prob_minus_half[c];
    for (unsigned k = 0; k < na; ++k) ac = math::muladd(b.eta_table[c * na + k], w[k], ac);
    a[c] = ac;
    top = c == 0 ? ac : std::max(top, ac);
  }
  double sum = 0.0;
  for (unsigned c = 0; c < b.components; ++c) sum += math::exp(a[c] - top);
  return math::exp(-(top + math::log(sum)));
}

// ------------------------------------------------------------------ chunks
//
// A slab is chunks [c0, c0 + chunks) of a run of `units` units (paths, or
// antithetic pairs); its values sit in one buffer from the slab's first unit
// on, `per` values a unit.

struct Slab {
  std::uint64_t c0 = 0;
  std::uint64_t chunks = 0;
  std::uint64_t units = 0;  // of the whole run
  std::uint64_t first = 0;  // first unit of the slab
  unsigned per = 1;         // values per unit
};

// Values [begin, end) of chunk j of the slab, relative to the slab buffer.
MCR_HD inline void chunk_values(const Slab& s, std::uint64_t j, std::uint64_t& begin,
                                std::uint64_t& end) {
  const PathRange r = chunk_range(s.c0 + j, s.units);
  begin = s.per * (r.first - s.first);
  end = s.per * (r.last - s.first);
}

struct MomentsState {
  std::uint64_t n;
  double mean;
  double m2;
};

// ------------------------------------------------------------------ driver

template <class Exec>
using Buffer = typename Exec::template Buffer<double>;

// Book and Shifts in executor memory.
template <class Exec>
struct DeviceBook {
  typename Exec::template Buffer<double> chol, spot, drift, vol, quantity;
  typename Exec::template Buffer<OptionTerms> option;
  typename Exec::template Buffer<double> shift, tilt, cumulative, log_prob_minus_half,
      shift_table, eta_table;
  KernelBook view;

  DeviceBook(Exec& ex, const Book& b, const Shifts& s)
      : chol(ex.upload(b.chol)), spot(ex.upload(b.spot)), drift(ex.upload(b.drift_term)),
        vol(ex.upload(b.vol_term)), quantity(ex.upload(b.quantity)), option(ex.upload(b.options)),
        shift(ex.upload(s.shift)), tilt(ex.upload(s.tilt)), cumulative(ex.upload(s.cumulative)),
        log_prob_minus_half(ex.upload(s.log_prob_minus_half)),
        shift_table(ex.upload(s.shift_table)), eta_table(ex.upload(s.eta_table)) {
    view.assets = static_cast<unsigned>(b.assets);
    view.options = static_cast<unsigned>(b.options.size());
    view.components = static_cast<unsigned>(s.components);
    view.chol = chol.get();
    view.spot = spot.get();
    view.drift = drift.get();
    view.vol = vol.get();
    view.quantity = quantity.get();
    view.option = option.get();
    view.shift = shift.get();
    view.tilt = tilt.get();
    view.half_norm_sq = s.half_norm_sq;
    view.cumulative = cumulative.get();
    view.log_prob_minus_half = log_prob_minus_half.get();
    view.shift_table = shift_table.get();
    view.eta_table = eta_table.get();
  }
};

inline void check_inputs(const Book& book, const Shifts& shifts, Kind kind,
                         const GpuOptions& opt, bool fused) {
  if (fused != math::kFusedMulAdd)
    throw std::runtime_error(
        "mcr::cuda: the kernels were built to round multiply-adds differently from the caller "
        "(build both with the same FMA setting, or set MCR_FUSED_MULADD for both)");
  if (book.assets == 0 || book.assets > kMaxAssets)
    throw std::invalid_argument("mcr::cuda: need 1 to 128 assets");
  if (opt.slab_chunks == 0) throw std::invalid_argument("mcr::cuda: slab_chunks must be positive");
  if (kind == Kind::shifted &&
      (shifts.components == 0 || shifts.components > ShiftMixture::kMaxComponents))
    throw std::invalid_argument("mcr::cuda: need 1 to 64 shift components");
}

// The path kernel over units [first, first + count): P&L (and weights) into
// executor memory, per values a unit.
template <class Exec>
void run_paths(Exec& ex, const KernelBook& b, Kind kind, std::uint64_t seed, std::uint64_t first,
               std::uint64_t count, double* pnl, double* weight) {
  if (kind == Kind::shifted) {
    ex.each(count, [=] MCR_HD(std::uint64_t t) {
      double w[kMaxAssets];
      const std::uint64_t path = first + t;
      correlated_normals(b, seed, path, w);
      weight[t] = b.components == 1 ? one_shift(b, w) : mixture_shift(b, seed, path, w);
      pnl[t] = path_pnl(b, w, false);
    });
  } else if (kind == Kind::antithetic) {
    ex.each(count, [=] MCR_HD(std::uint64_t t) {
      double w[kMaxAssets];
      correlated_normals(b, seed, first + t, w);
      pnl[2 * t] = path_pnl(b, w, false);
      pnl[2 * t + 1] = path_pnl(b, w, true);
    });
  } else {
    ex.each(count, [=] MCR_HD(std::uint64_t t) {
      double w[kMaxAssets];
      correlated_normals(b, seed, first + t, w);
      pnl[t] = path_pnl(b, w, false);
    });
  }
}

// Units [first, last) into host memory: pnl gets per values a unit, weight
// one a unit when shifted. In slabs of opt.slab_chunks chunks' worth of units.
template <class Exec>
void simulate(Exec& ex, const Book& book, const Shifts& shifts, Kind kind, std::uint64_t seed,
              std::uint64_t first, std::uint64_t last, double* pnl, double* weight,
              const GpuOptions& opt, bool fused) {
  check_inputs(book, shifts, kind, opt, fused);
  ex.select(opt.device);
  const DeviceBook<Exec> dev(ex, book, shifts);
  const unsigned per = kind == Kind::antithetic ? 2 : 1;
  const std::uint64_t step = opt.slab_chunks * kPathsPerChunk;
  const std::uint64_t most = std::min(last - first, step);
  auto x = ex.template alloc<double>(per * most);
  auto w = ex.template alloc<double>(kind == Kind::shifted ? most : 0);
  for (std::uint64_t i = first; i < last;) {
    const std::uint64_t count = std::min(last - i, step);
    run_paths(ex, dev.view, kind, seed, i, count, x.get(), w.get());
    ex.download(x, pnl + per * (i - first), per * count);
    if (kind == Kind::shifted) ex.download(w, weight + (i - first), count);
    i += count;
  }
}

// Exclusive prefix sums of counts; returns the total.
inline std::uint64_t offsets_of(const std::vector<std::uint64_t>& counts,
                                std::vector<std::uint64_t>& offsets) {
  offsets.resize(counts.size());
  std::uint64_t total = 0;
  for (std::size_t j = 0; j < counts.size(); ++j) {
    offsets[j] = total;
    total += counts[j];
  }
  return total;
}

// run_risk_shard for chunks `range` of a planned run, slab by slab: the paths,
// then per chunk the moments (eight Welford lanes, merged in lane order as
// LaneMoments::total does) and the values at or below the pivot, or with
// importance sampling the sums below each bracket and the values inside it. A
// chunk's values are walked in path order by one thread, so they come out in
// the CPU's order; counts first, then the writes at prefix-sum offsets.
template <class Exec>
[[nodiscard]] RiskShard run_shard(Exec& ex, const Book& book, const Shifts& shifts,
                                  const RiskPlan& plan, ChunkRange range, const GpuOptions& opt,
                                  bool fused) {
  const Kind kind = plan.importance_sampling ? Kind::shifted
                    : plan.antithetic        ? Kind::antithetic
                                             : Kind::plain;
  check_inputs(book, shifts, kind, opt, fused);
  ex.select(opt.device);
  const DeviceBook<Exec> dev(ex, book, shifts);
  const unsigned per = kind == Kind::antithetic ? 2 : 1;
  const bool shifted = kind == Kind::shifted;
  const std::size_t k_conf = plan.confidences.size();

  RiskShard shard;
  shard.chunks = range;
  if (shifted) {
    shard.below.assign(k_conf, {});
    shard.inside.resize(k_conf);
  }

  const std::uint64_t slab_max = std::min(opt.slab_chunks, range.last - range.first);
  const std::uint64_t values_max = per * slab_max * kPathsPerChunk;
  auto x = ex.template alloc<double>(values_max);
  auto w = ex.template alloc<double>(shifted ? values_max : 0);
  auto lanes = ex.template alloc<MomentsState>(shifted ? 0 : slab_max * kLanes);
  auto counts = ex.template alloc<std::uint64_t>(slab_max);
  auto offsets = ex.template alloc<std::uint64_t>(slab_max);
  auto below = ex.template alloc<BelowSums>(shifted ? slab_max : 0);
  auto kept = ex.template alloc<double>(shifted ? 0 : values_max);
  auto inside = ex.template alloc<WeightedValue>(shifted ? values_max : 0);

  std::vector<MomentsState> lane_host;
  std::vector<std::uint64_t> count_host, offset_host;
  std::vector<BelowSums> below_host;

  for (std::uint64_t c0 = range.first; c0 < range.last;) {
    Slab s;
    s.c0 = c0;
    s.chunks = std::min(opt.slab_chunks, range.last - c0);
    s.units = plan.units;
    s.first = chunk_range(c0, plan.units).first;
    s.per = per;
    const std::uint64_t unit_end = chunk_range(c0 + s.chunks - 1, plan.units).last;
    double* xs = x.get();
    double* ws = w.get();
    run_paths(ex, dev.view, kind, plan.seed, s.first, unit_end - s.first, xs, ws);
    const auto nc = static_cast<std::size_t>(s.chunks);
    count_host.resize(nc);
    std::uint64_t* cnt = counts.get();
    std::uint64_t* off = offsets.get();

    if (!shifted) {
      lane_host.resize(nc * kLanes);
      MomentsState* ln = lanes.get();
      for (int pass = 0; pass < (kind == Kind::antithetic ? 2 : 1); ++pass) {
        const bool pair_means = pass == 1;
        // Lane l of chunk j: values l, l + 8, ... of the chunk, as LaneMoments
        // adds them, or the pair means 0.5 (v[2i] + v[2i + 1]).
        ex.each(s.chunks * kLanes, [=] MCR_HD(std::uint64_t t) {
          const std::uint64_t j = t / kLanes;
          const auto lane = static_cast<unsigned>(t % kLanes);
          std::uint64_t begin = 0, end = 0;
          chunk_values(s, j, begin, end);
          Moments m;
          if (!pair_means) {
            for (std::uint64_t i = begin + lane; i < end; i += kLanes) m.add(xs[i]);
          } else {
            const std::uint64_t pairs = (end - begin) / 2;
            for (std::uint64_t i = lane; i < pairs; i += kLanes)
              m.add(0.5 * (xs[begin + 2 * i] + xs[begin + 2 * i + 1]));
          }
          ln[t] = {m.count(), m.mean(), m.m2()};
        });
        ex.download(lanes, lane_host.data(), lane_host.size());
        std::vector<Moments>& dst = pair_means ? shard.pair_means : shard.values;
        for (std::size_t j = 0; j < nc; ++j) {
          Moments total;
          for (unsigned l = 0; l < kLanes; ++l) {
            const MomentsState& m = lane_host[j * kLanes + l];
            total.merge(Moments::from_state(m.n, m.mean, m.m2));
          }
          dst.push_back(total);
        }
      }
      // Values at or below the pivot, in chunk and path order.
      const double pivot = plan.pivot;
      ex.each(s.chunks, [=] MCR_HD(std::uint64_t j) {
        std::uint64_t begin = 0, end = 0;
        chunk_values(s, j, begin, end);
        std::uint64_t n = 0;
        for (std::uint64_t i = begin; i < end; ++i) n += xs[i] <= pivot;
        cnt[j] = n;
      });
      ex.download(counts, count_host.data(), nc);
      const std::uint64_t total = offsets_of(count_host, offset_host);
      if (total > 0) {
        ex.upload_to(offsets, offset_host.data(), nc);
        double* kp = kept.get();
        ex.each(s.chunks, [=] MCR_HD(std::uint64_t j) {
          std::uint64_t begin = 0, end = 0;
          chunk_values(s, j, begin, end);
          double* dst = kp + off[j];
          std::uint64_t n = 0;
          for (std::uint64_t i = begin; i < end; ++i)
            if (xs[i] <= pivot) dst[n++] = xs[i];
        });
        const std::size_t at = shard.kept.size();
        shard.kept.resize(at + static_cast<std::size_t>(total));
        ex.download(kept, shard.kept.data() + at, static_cast<std::size_t>(total));
      }
    } else {
      below_host.resize(nc);
      BelowSums* bl = below.get();
      WeightedValue* in = inside.get();
      for (std::size_t k = 0; k < k_conf; ++k) {
        const double lo = plan.brackets[k].lo;
        const double hi = plan.brackets[k].hi;
        // split_into for each chunk: below lo, the weight, weighted sum and
        // count, summed in path order; the count of values in [lo, hi].
        ex.each(s.chunks, [=] MCR_HD(std::uint64_t j) {
          std::uint64_t begin = 0, end = 0;
          chunk_values(s, j, begin, end);
          BelowSums b;
          std::uint64_t n = 0;
          for (std::uint64_t i = begin; i < end; ++i) {
            if (xs[i] < lo) {
              b.w += ws[i];
              b.wx = math::muladd(ws[i], xs[i], b.wx);
              ++b.count;
            } else if (xs[i] <= hi) {
              ++n;
            }
          }
          bl[j] = b;
          cnt[j] = n;
        });
        ex.download(below, below_host.data(), nc);
        ex.download(counts, count_host.data(), nc);
        shard.below[k].insert(shard.below[k].end(), below_host.begin(), below_host.end());
        const std::uint64_t total = offsets_of(count_host, offset_host);
        if (total == 0) continue;
        ex.upload_to(offsets, offset_host.data(), nc);
        ex.each(s.chunks, [=] MCR_HD(std::uint64_t j) {
          std::uint64_t begin = 0, end = 0;
          chunk_values(s, j, begin, end);
          WeightedValue* dst = in + off[j];
          std::uint64_t n = 0;
          for (std::uint64_t i = begin; i < end; ++i)
            if (!(xs[i] < lo) && xs[i] <= hi) dst[n++] = {xs[i], ws[i]};
        });
        std::vector<WeightedValue>& dst = shard.inside[k];
        const std::size_t at = dst.size();
        dst.resize(at + static_cast<std::size_t>(total));
        ex.download(inside, dst.data() + at, static_cast<std::size_t>(total));
      }
    }
    c0 += s.chunks;
  }
  return shard;
}

// ------------------------------------------------------------------ host executor

// Runs the kernels as loops over host memory: the GPU code, checkable anywhere.
struct HostExec {
  template <class T>
  class Buffer {
   public:
    Buffer() = default;
    explicit Buffer(std::vector<T> v) : v_(std::move(v)) {}
    [[nodiscard]] T* get() const noexcept { return const_cast<T*>(v_.data()); }
    [[nodiscard]] std::size_t size() const noexcept { return v_.size(); }

   private:
    std::vector<T> v_;
  };

  void select(int) {}
  template <class T>
  Buffer<T> alloc(std::size_t n) {
    return Buffer<T>(std::vector<T>(n));
  }
  template <class T>
  Buffer<T> upload(const std::vector<T>& v) {
    return Buffer<T>(v);
  }
  template <class T>
  void download(const Buffer<T>& b, T* dst, std::size_t n) {
    std::copy(b.get(), b.get() + n, dst);
  }
  template <class T>
  void upload_to(Buffer<T>& b, const T* src, std::size_t n) {
    std::copy(src, src + n, b.get());
  }
  template <class F>
  void each(std::uint64_t n, F f) {
    for (std::uint64_t t = 0; t < n; ++t) f(t);
  }
};

}  // namespace mcr::cuda::engine
