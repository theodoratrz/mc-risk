#pragma once
// Moving sharded risk runs between processes and machines (see "sharded runs"
// in mcr/risk.hpp):
//
//   RiskJob           a run's inputs, read from and written to a small text
//                     format, so every process builds the same model, portfolio
//                     and options, and so the same plan.
//   risk_fingerprint  a 64-bit hash of the job, the plan and the build's FMA
//                     setting. Shard files carry it; a merge refuses shards
//                     made for another job, another plan (after widen_plan) or
//                     by a build that rounds differently.
//   write_shard,      a shard's per-chunk results as a binary file with a
//   read_shard        checksum, so a truncated or corrupted file is detected
//                     (and the shard run again) rather than merged.
//
// Doubles are stored as their bits, little-endian, so a shard file means the
// same thing on every machine that can read it.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <iterator>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/fastmath.hpp"
#include "mcr/linalg.hpp"
#include "mcr/multi_gbm.hpp"
#include "mcr/risk.hpp"

namespace mcr {

static_assert(std::endian::native == std::endian::little,
              "risk_io stores doubles as little-endian bits");

// ------------------------------------------------------------------ the job
//
// Text, one setting per line, '#' starts a comment:
//
//   asset 100 0.05 0.25          spot, drift, vol; one line per asset
//   correlation 1 0.5            one row per line, one line per asset
//   horizon 0.0396825            years
//   positions 10 -25             units per asset
//   option put 0 95 0.25 -100    call or put, asset (from 0), strike, expiry in
//                                years, contracts; one line per option
//   rate 0.03                    for revaluing options; default 0
//   paths 100000000
//   seed 42
//   confidences 0.99 0.999
//   antithetic 0                 0 or 1; likewise the next two
//   importance_sampling 0
//   shift_mixture 0
//   importance_shift nan         standard deviations; nan = automatic
//
// Correlation defaults to the identity. Numbers are read with strtod, so hex
// floats give exact values.
struct RiskJob {
  std::vector<Asset> assets;
  std::vector<std::vector<double>> correlation;  // empty = identity
  double horizon = 0.0;
  std::vector<double> positions;
  std::vector<EuropeanOption> options;
  double rate = 0.0;
  std::uint64_t paths = 0;
  std::uint64_t seed = 0;
  std::vector<double> confidences;
  bool antithetic = false;
  bool importance_sampling = false;
  bool shift_mixture = false;
  double importance_shift = std::numeric_limits<double>::quiet_NaN();

  [[nodiscard]] CorrelatedGbm model() const {
    const std::size_t n = assets.size();
    Matrix rho = Matrix::identity(n);
    if (!correlation.empty()) {
      if (correlation.size() != n)
        throw std::invalid_argument("RiskJob: one correlation row per asset");
      for (std::size_t i = 0; i < n; ++i) {
        if (correlation[i].size() != n)
          throw std::invalid_argument("RiskJob: correlation rows need one entry per asset");
        for (std::size_t j = 0; j < n; ++j) rho(i, j) = correlation[i][j];
      }
    }
    return CorrelatedGbm(assets, rho, horizon);
  }
  [[nodiscard]] Portfolio portfolio() const { return Portfolio{positions, options, rate}; }
  [[nodiscard]] RiskOptions risk_options() const {
    RiskOptions opt;
    opt.antithetic = antithetic;
    opt.importance_sampling = importance_sampling;
    opt.shift_mixture = shift_mixture;
    opt.importance_shift = importance_shift;
    return opt;
  }
};

namespace detail {

[[nodiscard]] inline double parse_double(const std::string& word, const std::string& key) {
  const char* begin = word.c_str();
  char* end = nullptr;
  const double v = std::strtod(begin, &end);
  if (end == begin || *end != '\0')
    throw std::invalid_argument("read_job: '" + key + "' needs numbers, got '" + word + "'");
  return v;
}

[[nodiscard]] inline std::uint64_t parse_count(const std::string& word, const std::string& key) {
  if (word.empty() || word.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("read_job: '" + key + "' needs a whole number, got '" + word +
                                "'");
  return std::stoull(word);
}

[[nodiscard]] inline bool parse_flag(const std::string& word, const std::string& key) {
  if (word == "0") return false;
  if (word == "1") return true;
  throw std::invalid_argument("read_job: '" + key + "' must be 0 or 1");
}

// Shortest decimal that reads back to the same double.
[[nodiscard]] inline std::string exact(double v) {
  if (std::isnan(v)) return "nan";
  char buf[32];
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(buf, sizeof buf, "%.*g", digits, v);
    if (std::strtod(buf, nullptr) == v) break;
  }
  return buf;
}

}  // namespace detail

// Throws std::invalid_argument on an unknown key, a malformed or missing value,
// or a job without assets, horizon or paths. The model's own checks (positive
// definite correlation and so on) run when it is built.
[[nodiscard]] inline RiskJob read_job(std::istream& in) {
  RiskJob job;
  bool have_horizon = false, have_paths = false, have_positions = false;
  std::string line;
  while (std::getline(in, line)) {
    if (const auto hash = line.find('#'); hash != std::string::npos) line.erase(hash);
    std::istringstream words(line);
    std::string key;
    if (!(words >> key)) continue;
    std::vector<std::string> args{std::istream_iterator<std::string>(words), {}};
    auto one = [&]() -> const std::string& {
      if (args.size() != 1) throw std::invalid_argument("read_job: '" + key + "' takes one value");
      return args[0];
    };
    auto numbers = [&] {
      std::vector<double> v;
      for (const std::string& a : args) v.push_back(detail::parse_double(a, key));
      return v;
    };
    if (key == "asset") {
      const auto v = numbers();
      if (v.size() != 3) throw std::invalid_argument("read_job: 'asset' takes spot, drift, vol");
      job.assets.push_back({v[0], v[1], v[2]});
    } else if (key == "correlation") {
      job.correlation.push_back(numbers());
    } else if (key == "horizon") {
      job.horizon = detail::parse_double(one(), key);
      have_horizon = true;
    } else if (key == "positions") {
      job.positions = numbers();
      have_positions = true;
    } else if (key == "option") {
      if (args.size() != 5 || (args[0] != "call" && args[0] != "put"))
        throw std::invalid_argument(
            "read_job: 'option' takes call or put, asset, strike, expiry, contracts");
      job.options.push_back({static_cast<std::size_t>(detail::parse_count(args[1], key)),
                             args[0] == "call" ? OptionKind::call : OptionKind::put,
                             detail::parse_double(args[2], key), detail::parse_double(args[3], key),
                             detail::parse_double(args[4], key)});
    } else if (key == "rate") {
      job.rate = detail::parse_double(one(), key);
    } else if (key == "paths") {
      job.paths = detail::parse_count(one(), key);
      have_paths = true;
    } else if (key == "seed") {
      job.seed = detail::parse_count(one(), key);
    } else if (key == "confidences") {
      job.confidences = numbers();
    } else if (key == "antithetic") {
      job.antithetic = detail::parse_flag(one(), key);
    } else if (key == "importance_sampling") {
      job.importance_sampling = detail::parse_flag(one(), key);
    } else if (key == "shift_mixture") {
      job.shift_mixture = detail::parse_flag(one(), key);
    } else if (key == "importance_shift") {
      job.importance_shift = detail::parse_double(one(), key);
    } else {
      throw std::invalid_argument("read_job: unknown setting '" + key + "'");
    }
  }
  if (job.assets.empty() || !have_horizon || !have_paths || !have_positions)
    throw std::invalid_argument("read_job: a job needs assets, horizon, positions and paths");
  return job;
}

// The job as read_job reads it, every number exact.
inline void write_job(std::ostream& out, const RiskJob& job) {
  using detail::exact;
  for (const Asset& a : job.assets)
    out << "asset " << exact(a.spot) << ' ' << exact(a.drift) << ' ' << exact(a.vol) << '\n';
  for (const auto& row : job.correlation) {
    out << "correlation";
    for (double v : row) out << ' ' << exact(v);
    out << '\n';
  }
  out << "horizon " << exact(job.horizon) << "\npositions";
  for (double q : job.positions) out << ' ' << exact(q);
  for (const EuropeanOption& o : job.options)
    out << "\noption " << (o.kind == OptionKind::call ? "call " : "put ") << o.asset << ' '
        << exact(o.strike) << ' ' << exact(o.expiry) << ' ' << exact(o.quantity);
  out << "\nrate " << exact(job.rate) << "\npaths " << job.paths << "\nseed " << job.seed
      << "\nconfidences";
  for (double c : job.confidences) out << ' ' << exact(c);
  out << "\nantithetic " << job.antithetic << "\nimportance_sampling "
      << job.importance_sampling << "\nshift_mixture " << job.shift_mixture
      << "\nimportance_shift " << exact(job.importance_shift) << '\n';
}

// ------------------------------------------------------------ fingerprint

namespace detail {

// FNV-1a, 64-bit.
class Fnv1a {
 public:
  void bytes(const void* p, std::size_t n) noexcept {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h_ ^= b[i];
      h_ *= 0x100000001b3ULL;
    }
  }
  void u64(std::uint64_t v) noexcept { bytes(&v, sizeof v); }
  void f64(double v) noexcept { u64(std::bit_cast<std::uint64_t>(v)); }
  void f64s(const std::vector<double>& v) noexcept {
    u64(v.size());
    for (double x : v) f64(x);
  }
  [[nodiscard]] std::uint64_t value() const noexcept { return h_; }

 private:
  std::uint64_t h_ = 0xcbf29ce484222325ULL;
};

}  // namespace detail

inline constexpr std::uint32_t kShardFormatVersion = 1;

// Hash of everything a shard's bits depend on: the job, the plan made from it
// (pivot, brackets and shift tables, which also differ between builds that
// round differently) and the build's FMA setting.
[[nodiscard]] inline std::uint64_t risk_fingerprint(const RiskJob& job, const RiskPlan& plan) {
  detail::Fnv1a h;
  h.u64(kShardFormatVersion);
  h.u64(math::kFusedMulAdd ? 1 : 0);
  h.u64(job.assets.size());
  for (const Asset& a : job.assets) {
    h.f64(a.spot);
    h.f64(a.drift);
    h.f64(a.vol);
  }
  h.u64(job.correlation.size());
  for (const auto& row : job.correlation) h.f64s(row);
  h.f64(job.horizon);
  h.f64s(job.positions);
  h.u64(job.options.size());
  for (const EuropeanOption& o : job.options) {
    h.u64(o.asset);
    h.u64(o.kind == OptionKind::call ? 0 : 1);
    h.f64(o.strike);
    h.f64(o.expiry);
    h.f64(o.quantity);
  }
  h.f64(job.rate);
  h.u64(job.paths);
  h.u64(job.seed);
  h.f64s(job.confidences);
  h.u64(job.antithetic);
  h.u64(job.importance_sampling);
  h.u64(job.shift_mixture);
  h.f64(job.importance_shift);
  h.u64(plan.chunks);
  h.f64(plan.pivot);
  h.u64(plan.brackets.size());
  for (const detail::Bracket& b : plan.brackets) {
    h.f64(b.lo);
    h.f64(b.hi);
  }
  h.f64s(plan.mix.probabilities());
  h.f64s(plan.mix.shift_table());
  h.f64s(plan.mix.eta_table());
  return h.value();
}

// ------------------------------------------------------------- shard files
//
// "MCRSHARD", u32 format version, u32 flags (bit 0: FMA build), u64
// fingerprint, u64 first and last chunk, u64 counts (values, pair means, kept,
// confidences, then per confidence the below and inside counts), the data
// (Moments as count, mean, m2; kept values; below sums as w, wx, count; inside
// values as x, w), and a final u64 FNV-1a checksum of everything before it.

namespace detail {

class ShardWriter {
 public:
  void u64(std::uint64_t v) { put(&v, 8); }
  void u32(std::uint32_t v) { put(&v, 4); }
  void f64(double v) { put(&v, 8); }
  void put(const void* p, std::size_t n) {
    const auto* b = static_cast<const char*>(p);
    buf_.insert(buf_.end(), b, b + n);
  }
  std::vector<char>& buffer() { return buf_; }

 private:
  std::vector<char> buf_;
};

class ShardReader {
 public:
  ShardReader(const char* p, std::size_t n) : p_(p), end_(p + n) {}
  std::uint64_t u64() { return get<std::uint64_t>(); }
  std::uint32_t u32() { return get<std::uint32_t>(); }
  double f64() { return get<double>(); }
  // A count of items of `item_bytes` each that must still fit in the file, so
  // a corrupt count cannot ask for a huge allocation.
  std::size_t count(std::size_t item_bytes) {
    const std::uint64_t n = u64();
    if (n > static_cast<std::uint64_t>(end_ - p_) / item_bytes)
      throw std::runtime_error("read_shard: counts larger than the file");
    return static_cast<std::size_t>(n);
  }
  [[nodiscard]] bool done() const { return p_ == end_; }

 private:
  template <class T>
  T get() {
    if (static_cast<std::size_t>(end_ - p_) < sizeof(T))
      throw std::runtime_error("read_shard: file ends early");
    T v;
    std::memcpy(&v, p_, sizeof(T));
    p_ += sizeof(T);
    return v;
  }
  const char* p_;
  const char* end_;
};

inline constexpr char kShardMagic[8] = {'M', 'C', 'R', 'S', 'H', 'A', 'R', 'D'};

}  // namespace detail

inline void write_shard(std::ostream& out, std::uint64_t fingerprint, const RiskShard& s) {
  detail::ShardWriter w;
  w.put(detail::kShardMagic, sizeof detail::kShardMagic);
  w.u32(kShardFormatVersion);
  w.u32(math::kFusedMulAdd ? 1u : 0u);
  w.u64(fingerprint);
  w.u64(s.chunks.first);
  w.u64(s.chunks.last);
  w.u64(s.values.size());
  w.u64(s.pair_means.size());
  w.u64(s.kept.size());
  w.u64(s.below.size());
  for (std::size_t k = 0; k < s.below.size(); ++k) {
    w.u64(s.below[k].size());
    w.u64(k < s.inside.size() ? s.inside[k].size() : 0);
  }
  for (const auto* ms : {&s.values, &s.pair_means})
    for (const Moments& m : *ms) {
      w.u64(m.count());
      w.f64(m.mean());
      w.f64(m.m2());
    }
  for (double v : s.kept) w.f64(v);
  for (const auto& below : s.below)
    for (const BelowSums& b : below) {
      w.f64(b.w);
      w.f64(b.wx);
      w.u64(b.count);
    }
  for (const auto& inside : s.inside)
    for (const detail::WeightedValue& v : inside) {
      w.f64(v.x);
      w.f64(v.w);
    }
  detail::Fnv1a h;
  h.bytes(w.buffer().data(), w.buffer().size());
  w.u64(h.value());
  out.write(w.buffer().data(), static_cast<std::streamsize>(w.buffer().size()));
  if (!out) throw std::runtime_error("write_shard: write failed");
}

// Reads a shard written by write_shard. Throws std::runtime_error if the file
// is truncated or corrupted (checksum), was written by another format version
// or FMA setting, or carries a fingerprint other than `fingerprint`.
[[nodiscard]] inline RiskShard read_shard(std::istream& in, std::uint64_t fingerprint) {
  const std::vector<char> data{std::istreambuf_iterator<char>(in), {}};
  constexpr std::size_t kHeader = 8 + 4 + 4 + 8;
  if (data.size() < kHeader + 8) throw std::runtime_error("read_shard: file too short");
  detail::Fnv1a h;
  h.bytes(data.data(), data.size() - 8);
  std::uint64_t stored;
  std::memcpy(&stored, data.data() + data.size() - 8, 8);
  if (stored != h.value()) throw std::runtime_error("read_shard: checksum mismatch");
  if (std::memcmp(data.data(), detail::kShardMagic, sizeof detail::kShardMagic) != 0)
    throw std::runtime_error("read_shard: not a shard file");

  detail::ShardReader r(data.data() + 8, data.size() - 16);
  if (r.u32() != kShardFormatVersion) throw std::runtime_error("read_shard: other format version");
  if (r.u32() != (math::kFusedMulAdd ? 1u : 0u))
    throw std::runtime_error("read_shard: written by a build with another FMA setting");
  if (r.u64() != fingerprint)
    throw std::runtime_error("read_shard: shard belongs to another job or plan");
  RiskShard s;
  s.chunks.first = r.u64();
  s.chunks.last = r.u64();
  s.values.resize(r.count(24));
  s.pair_means.resize(r.count(24));
  s.kept.resize(r.count(8));
  const std::size_t k_conf = r.count(16);
  s.below.resize(k_conf);
  s.inside.resize(k_conf);
  for (std::size_t k = 0; k < k_conf; ++k) {
    s.below[k].resize(r.count(24));
    s.inside[k].resize(r.count(16));
  }
  for (auto* ms : {&s.values, &s.pair_means})
    for (Moments& m : *ms) {
      const std::uint64_t n = r.u64();
      const double mean = r.f64();
      m = Moments::from_state(n, mean, r.f64());
    }
  for (double& v : s.kept) v = r.f64();
  for (auto& below : s.below)
    for (BelowSums& b : below) {
      b.w = r.f64();
      b.wx = r.f64();
      b.count = r.u64();
    }
  for (auto& inside : s.inside)
    for (detail::WeightedValue& v : inside) {
      v.x = r.f64();
      v.w = r.f64();
    }
  if (!r.done()) throw std::runtime_error("read_shard: trailing bytes");
  return s;
}

}  // namespace mcr
