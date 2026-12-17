# mcrisk

Python bindings for [mc-risk](../README.md), a C++20 Monte Carlo engine for
Value at Risk and Expected Shortfall (CVaR) of books of correlated assets.

```sh
pip install .            # from the repository root; builds the C++ with CMake
python -m unittest discover -s python/tests
```

```python
import mcrisk
cal = mcrisk.calibrate_gbm(prices)  # prices: (days, assets), oldest first
r = mcrisk.simulate_risk(cal["spots"], cal["drifts"], cal["vols"], cal["correlation"],
                         horizon=10 / 252, positions=[100.0, -50.0], paths=1_000_000,
                         seed=1, confidences=[0.99, 0.999])
r["var"], r["cvar"]
```

The API is small on purpose: `calibrate_gbm`, `simulate_risk` and
`delta_normal_tail_risk`. Results depend only on the inputs and the seed, not
on the thread count. For the OpenMP backend, build with
`pip install . -C cmake.define.MCR_OPENMP=ON` and pass `backend="openmp"`.
See [notebooks/fx_var.ipynb](../notebooks/fx_var.ipynb) for a worked example
on Federal Reserve H.10 exchange rates.
