// Calibrate the engine's GBM model to a daily price history and write a risk
// job for mcr_risk, with a report on how well the model's assumptions fit.
//
//   mcr_calibrate PRICES.csv --job OUT.job [options]
//
// Options:
//   --per-usd A,B,...     columns quoted in units per USD (inverted to USD per unit)
//   --notional X          USD held long in each column's asset (default 1e6)
//   --horizon-days D      the job's horizon in trading days (default 10)
//   --drift zero|estimated  the job's drift (default zero: see below)
//   --paths N --seed S --confidences 0.99,0.999   copied into the job
//
// The report (stdout) gives per asset the annualised vol and drift estimates,
// the correlation matrix, and a normality check of the daily log returns
// (skewness, excess kurtosis, Jarque-Bera, and counts beyond 3 and 4 standard
// deviations against what a normal distribution gives). It then compares
// one-day VaR and CVaR of the book three ways: the engine with the calibrated
// model, the delta-normal closed form, and historical simulation over the same
// returns. The drift defaults to zero because its estimate from a few years of
// data is mostly noise (standard error vol / sqrt(years), printed too).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "mcr/price_csv.hpp"
#include "mcr/returns.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/risk_io.hpp"
#include "mcr/thread_pool.hpp"

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, sep))
    if (!part.empty()) out.push_back(part);
  return out;
}

[[noreturn]] void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s PRICES.csv --job OUT.job [--per-usd A,B] [--notional X]\n"
               "       [--horizon-days D] [--drift zero|estimated] [--paths N] [--seed S]\n"
               "       [--confidences 0.99,0.999]\n",
               argv0);
  std::exit(2);
}

struct Shape {
  double skew, excess_kurtosis, jarque_bera;
  std::size_t beyond3, beyond4;
};

Shape shape(const mcr::Matrix& r, std::size_t col) {
  const std::size_t n = r.rows();
  double mean = 0.0;
  for (std::size_t t = 0; t < n; ++t) mean += r(t, col);
  mean /= static_cast<double>(n);
  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (std::size_t t = 0; t < n; ++t) {
    const double d = r(t, col) - mean;
    m2 += d * d;
    m3 += d * d * d;
    m4 += d * d * d * d;
  }
  const double nn = static_cast<double>(n);
  m2 /= nn;
  m3 /= nn;
  m4 /= nn;
  Shape s{m3 / std::pow(m2, 1.5), m4 / (m2 * m2) - 3.0, 0.0, 0, 0};
  s.jarque_bera = nn / 6.0 * (s.skew * s.skew + s.excess_kurtosis * s.excess_kurtosis / 4.0);
  const double sd = std::sqrt(m2);
  for (std::size_t t = 0; t < n; ++t) {
    const double z = std::abs(r(t, col) - mean) / sd;
    s.beyond3 += z > 3.0;
    s.beyond4 += z > 4.0;
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) usage(argv[0]);
  std::string csv = argv[1], job_path, drift = "zero";
  std::vector<std::string> per_usd;
  double notional = 1e6, horizon_days = 10.0;
  std::uint64_t paths = 10'000'000, seed = 42;
  std::vector<double> confidences{0.99, 0.999};
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) usage(argv[0]);
    const std::string v = argv[++i];
    if (a == "--job") job_path = v;
    else if (a == "--per-usd") per_usd = split(v, ',');
    else if (a == "--notional") notional = std::atof(v.c_str());
    else if (a == "--horizon-days") horizon_days = std::atof(v.c_str());
    else if (a == "--drift") drift = v;
    else if (a == "--paths") paths = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--confidences") {
      confidences.clear();
      for (const auto& c : split(v, ',')) confidences.push_back(std::atof(c.c_str()));
    } else usage(argv[0]);
  }
  if (job_path.empty() || (drift != "zero" && drift != "estimated") || !(notional > 0.0) ||
      !(horizon_days > 0.0) || paths == 0 || confidences.empty())
    usage(argv[0]);

  try {
    std::ifstream in(csv);
    if (!in) throw std::runtime_error("cannot open " + csv);
    auto table = mcr::read_price_csv(in);
    const std::size_t n = table.names.size();
    for (const auto& name : per_usd) {
      const auto it = std::find(table.names.begin(), table.names.end(), name);
      if (it == table.names.end()) throw std::runtime_error("--per-usd: no column " + name);
      const auto j = static_cast<std::size_t>(it - table.names.begin());
      for (std::size_t t = 0; t < table.dates.size(); ++t) table.prices(t, j) = 1.0 / table.prices(t, j);
    }

    constexpr double kDaysPerYear = 252.0;
    const auto cal = mcr::calibrate_gbm(table.prices, kDaysPerYear);
    const mcr::Matrix r = mcr::log_returns(table.prices);
    const double years = static_cast<double>(r.rows()) / kDaysPerYear;

    std::printf("Calibration from %s: %zu assets, %s to %s, %llu daily log returns (%.2f years)\n",
                csv.c_str(), n, table.dates.front().c_str(), table.dates.back().c_str(),
                static_cast<unsigned long long>(cal.observations), years);
    if (!per_usd.empty()) {
      std::printf("Inverted to USD per unit:");
      for (const auto& p : per_usd) std::printf(" %s", p.c_str());
      std::printf("\n");
    }
    std::printf("\n%-5s %12s %9s %22s\n", "asset", "spot (USD)", "vol", "drift +- 1 s.e.");
    for (std::size_t i = 0; i < n; ++i)
      std::printf("%-5s %12.6g %8.2f%% %+9.2f%% +- %5.2f%%\n", table.names[i].c_str(),
                  cal.assets[i].spot, 100 * cal.assets[i].vol, 100 * cal.assets[i].drift,
                  100 * cal.assets[i].vol / std::sqrt(years));

    std::printf("\nCorrelation of daily log returns:\n      ");
    for (const auto& name : table.names) std::printf("%7s", name.c_str());
    std::printf("\n");
    for (std::size_t i = 0; i < n; ++i) {
      std::printf("%-6s", table.names[i].c_str());
      for (std::size_t j = 0; j < n; ++j) std::printf("%7.3f", cal.correlation(i, j));
      std::printf("\n");
    }

    const double nn = static_cast<double>(r.rows());
    std::printf(
        "\nNormality of daily log returns (a normal has skew 0, excess kurtosis 0, and\n"
        "%.1f values beyond 3 s.d. and %.2f beyond 4 s.d. in %zu; Jarque-Bera p-value\n"
        "= exp(-JB/2), chi-squared with 2 degrees of freedom):\n",
        nn * 0.0026997960632601, nn * 6.334248366623996e-05, r.rows());
    std::printf("%-5s %8s %10s %12s %10s %9s %9s\n", "asset", "skew", "ex. kurt.", "JB", "p",
                ">3 s.d.", ">4 s.d.");
    for (std::size_t i = 0; i < n; ++i) {
      const auto s = shape(r, i);
      std::printf("%-5s %+8.3f %10.3f %12.1f %10.2e %9zu %9zu\n", table.names[i].c_str(), s.skew,
                  s.excess_kurtosis, s.jarque_bera, std::exp(-s.jarque_bera / 2.0), s.beyond3,
                  s.beyond4);
    }

    // The book: notional USD long in each asset, as units of the asset.
    mcr::Portfolio pf;
    for (const auto& a : cal.assets) pf.quantity.push_back(notional / a.spot);
    std::vector<mcr::Asset> assets = cal.assets;
    if (drift == "zero")
      for (auto& a : assets) a.drift = 0.0;

    // One day, three ways.
    const double day = 1.0 / kDaysPerYear;
    const mcr::CorrelatedGbm one_day(assets, cal.correlation, day);
    mcr::ThreadPool pool(0);
    const double conf1[] = {0.95, 0.99};
    const auto engine = mcr::simulate_risk(one_day, pf, 4'000'000, seed, conf1, &pool);
    std::vector<double> hist(r.rows());
    for (std::size_t t = 0; t < r.rows(); ++t) {
      double v = 0.0;
      for (std::size_t i = 0; i < n; ++i) v += pf.quantity[i] * assets[i].spot * std::expm1(r(t, i));
      hist[t] = v;
    }
    std::printf(
        "\nOne-day VaR / CVaR of the book (USD %.0f long in each), drift %s:\n"
        "%-11s %24s %24s %24s\n",
        notional, drift.c_str(), "confidence", "engine (4M paths)", "delta-normal",
        "historical simulation");
    for (std::size_t k = 0; k < 2; ++k) {
      const auto dn = mcr::analytic::delta_normal_tail_risk(assets, cal.correlation, pf, day, conf1[k]);
      std::vector<double> h = hist;
      const auto hs = mcr::tail_risk(h, conf1[k]);
      std::printf("%-11.3g %11.0f / %10.0f %11.0f / %10.0f %11.0f / %10.0f  (%llu worst days)\n",
                  conf1[k], engine.tails[k].var, engine.tails[k].cvar, dn.var, dn.cvar, hs.var,
                  hs.cvar, static_cast<unsigned long long>(hs.tail_size));
    }

    mcr::RiskJob job;
    job.assets = assets;
    job.correlation.assign(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) job.correlation[i][j] = cal.correlation(i, j);
    job.horizon = horizon_days / kDaysPerYear;
    job.positions = pf.quantity;
    job.paths = paths;
    job.seed = seed;
    job.confidences = confidences;
    std::ofstream out(job_path);
    if (!out) throw std::runtime_error("cannot write " + job_path);
    out << "# Written by mcr_calibrate from " << csv << " (" << table.dates.front() << " to "
        << table.dates.back() << ", " << cal.observations << " daily log returns).\n# Assets:";
    for (const auto& name : table.names) out << ' ' << name;
    char notional_text[64];
    std::snprintf(notional_text, sizeof notional_text, "%.0f", notional);
    out << " (spot in USD per unit); USD " << notional_text << " long in each; drift " << drift
        << ".\n";
    mcr::write_job(out, job);
    std::printf("\nWrote %s (horizon %g trading days)\n", job_path.c_str(), horizon_days);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mcr_calibrate: %s\n", e.what());
    return 1;
  }
  return 0;
}
