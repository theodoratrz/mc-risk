// Python bindings (pybind11) for the VaR workflow: calibrate a GBM model to
// prices, simulate VaR and CVaR, and the delta-normal closed form to compare.
// The Python-facing API and its documentation are in python/mcrisk/__init__.py.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcr/returns.hpp"
#include "mcr/risk.hpp"
#include "mcr/risk_analytic.hpp"
#include "mcr/thread_pool.hpp"

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<double> vec(const Array& a, const char* name) {
  if (a.ndim() != 1) throw std::invalid_argument(std::string(name) + " must be one-dimensional");
  return {a.data(), a.data() + a.size()};
}

mcr::Matrix matrix(const Array& a, const char* name) {
  if (a.ndim() != 2) throw std::invalid_argument(std::string(name) + " must be two-dimensional");
  mcr::Matrix m(static_cast<std::size_t>(a.shape(0)), static_cast<std::size_t>(a.shape(1)));
  const auto r = a.unchecked<2>();
  for (py::ssize_t i = 0; i < a.shape(0); ++i)
    for (py::ssize_t j = 0; j < a.shape(1); ++j)
      m(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) = r(i, j);
  return m;
}

py::array_t<double> to_numpy(const mcr::Matrix& m) {
  py::array_t<double> out({static_cast<py::ssize_t>(m.rows()), static_cast<py::ssize_t>(m.cols())});
  auto w = out.mutable_unchecked<2>();
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j)
      w(static_cast<py::ssize_t>(i), static_cast<py::ssize_t>(j)) = m(i, j);
  return out;
}

std::vector<mcr::Asset> assets(const Array& spots, const Array& drifts, const Array& vols) {
  const auto s = vec(spots, "spots"), d = vec(drifts, "drifts"), v = vec(vols, "vols");
  if (d.size() != s.size() || v.size() != s.size())
    throw std::invalid_argument("spots, drifts and vols must have the same length");
  std::vector<mcr::Asset> out;
  for (std::size_t i = 0; i < s.size(); ++i) out.push_back({s[i], d[i], v[i]});
  return out;
}

std::unique_ptr<mcr::ThreadPool> make_pool(std::size_t threads, const std::string& backend) {
  if (backend == "threads")
    return std::make_unique<mcr::ThreadPool>(threads, mcr::ThreadPool::Backend::threads);
  if (backend == "openmp")
    return std::make_unique<mcr::ThreadPool>(threads, mcr::ThreadPool::Backend::openmp);
  throw std::invalid_argument("backend must be 'threads' or 'openmp'");
}

py::dict simulate_risk(const Array& spots, const Array& drifts, const Array& vols,
                       const Array& correlation, double horizon, const Array& positions,
                       std::uint64_t paths, std::uint64_t seed, const Array& confidences,
                       bool antithetic, bool importance_sampling, bool shift_mixture,
                       std::size_t threads, const std::string& backend) {
  const mcr::CorrelatedGbm model(assets(spots, drifts, vols), matrix(correlation, "correlation"),
                                 horizon);
  const mcr::Portfolio pf{vec(positions, "positions")};
  const auto conf = vec(confidences, "confidences");
  mcr::RiskOptions opt;
  opt.antithetic = antithetic;
  opt.importance_sampling = importance_sampling;
  opt.shift_mixture = shift_mixture;
  const auto pool = make_pool(threads, backend);
  mcr::RiskReport r;
  {
    py::gil_scoped_release release;
    r = mcr::simulate_risk(model, pf, paths, seed, conf, pool.get(), opt);
  }
  std::vector<double> var, cvar;
  std::vector<std::uint64_t> tail;
  for (const auto& t : r.tails) {
    var.push_back(t.var);
    cvar.push_back(t.cvar);
    tail.push_back(t.tail_size);
  }
  const bool moments = r.pnl.count() > 0;
  py::dict d;
  d["confidences"] = py::array_t<double>(static_cast<py::ssize_t>(conf.size()), conf.data());
  d["var"] = py::array_t<double>(static_cast<py::ssize_t>(var.size()), var.data());
  d["cvar"] = py::array_t<double>(static_cast<py::ssize_t>(cvar.size()), cvar.data());
  d["tail_size"] = tail;
  d["pnl_mean"] = moments ? r.pnl.mean() : NAN;
  d["pnl_sd"] = moments ? std::sqrt(r.pnl.variance()) : NAN;
  d["mean_std_error"] = r.mean_std_error;
  d["paths"] = paths;
  d["shift_components"] = r.shift_components;
  return d;
}

py::dict delta_normal_tail_risk(const Array& spots, const Array& drifts, const Array& vols,
                                const Array& correlation, double horizon,
                                const Array& positions, const Array& confidences) {
  const auto a = assets(spots, drifts, vols);
  const auto rho = matrix(correlation, "correlation");
  const mcr::Portfolio pf{vec(positions, "positions")};
  std::vector<double> var, cvar;
  for (double c : vec(confidences, "confidences")) {
    const auto t = mcr::analytic::delta_normal_tail_risk(a, rho, pf, horizon, c);
    var.push_back(t.var);
    cvar.push_back(t.cvar);
  }
  py::dict d;
  d["var"] = py::array_t<double>(static_cast<py::ssize_t>(var.size()), var.data());
  d["cvar"] = py::array_t<double>(static_cast<py::ssize_t>(cvar.size()), cvar.data());
  return d;
}

py::dict calibrate_gbm(const Array& prices, double periods_per_year) {
  const auto cal = mcr::calibrate_gbm(matrix(prices, "prices"), periods_per_year);
  std::vector<double> spots, drifts, vols;
  for (const auto& a : cal.assets) {
    spots.push_back(a.spot);
    drifts.push_back(a.drift);
    vols.push_back(a.vol);
  }
  py::dict d;
  d["spots"] = py::array_t<double>(static_cast<py::ssize_t>(spots.size()), spots.data());
  d["drifts"] = py::array_t<double>(static_cast<py::ssize_t>(drifts.size()), drifts.data());
  d["vols"] = py::array_t<double>(static_cast<py::ssize_t>(vols.size()), vols.data());
  d["correlation"] = to_numpy(cal.correlation);
  d["observations"] = cal.observations;
  return d;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "mc-risk C++ engine (see the mcrisk package for documentation)";
  m.def("simulate_risk", &simulate_risk, py::arg("spots"), py::arg("drifts"), py::arg("vols"),
        py::arg("correlation"), py::arg("horizon"), py::arg("positions"), py::arg("paths"),
        py::arg("seed"), py::arg("confidences"), py::arg("antithetic"),
        py::arg("importance_sampling"), py::arg("shift_mixture"), py::arg("threads"),
        py::arg("backend"));
  m.def("delta_normal_tail_risk", &delta_normal_tail_risk, py::arg("spots"), py::arg("drifts"),
        py::arg("vols"), py::arg("correlation"), py::arg("horizon"), py::arg("positions"),
        py::arg("confidences"));
  m.def("calibrate_gbm", &calibrate_gbm, py::arg("prices"), py::arg("periods_per_year"));
  m.attr("openmp_available") = mcr::ThreadPool::openmp_available();
}
