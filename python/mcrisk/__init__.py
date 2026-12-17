"""Python bindings for mc-risk, the C++ Monte Carlo engine for VaR and CVaR.

Three functions cover the workflow from prices to risk:

    calibrate_gbm           fit correlated GBM to a price history
    simulate_risk           Monte Carlo VaR and CVaR of a linear book
    delta_normal_tail_risk  the delta-normal closed form, to compare

Every result is a pure function of the inputs and the seed: the same call gives
the same bits for any thread count and either backend. VaR and CVaR are
positive numbers for losses, in the units of the positions times the prices.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import _core

__all__ = ["calibrate_gbm", "simulate_risk", "delta_normal_tail_risk", "openmp_available"]

#: True if this build has the OpenMP backend (configure with MCR_OPENMP=ON).
openmp_available: bool = _core.openmp_available


def calibrate_gbm(prices, periods_per_year: float = 252.0) -> dict:
    """Fit correlated geometric Brownian motion to a price history.

    prices: array of shape (observations, assets), oldest row first, all
    positive. Returns a dict with spots (the last row), annualised drifts and
    vols, the correlation of the log returns, and the number of returns used.
    """
    return _core.calibrate_gbm(np.asarray(prices, dtype=float), float(periods_per_year))


def simulate_risk(
    spots,
    drifts,
    vols,
    correlation,
    horizon: float,
    positions,
    paths: int,
    seed: int,
    confidences: Sequence[float] = (0.99,),
    *,
    antithetic: bool = False,
    importance_sampling: bool = False,
    shift_mixture: bool = False,
    threads: int = 0,
    backend: str = "threads",
) -> dict:
    """Monte Carlo VaR and CVaR of a book of positions in correlated GBM assets.

    horizon is in years (one trading day is 1/252). positions are units held
    per asset, negative for short. threads=0 uses every hardware thread;
    backend is "threads" (std::thread pool) or "openmp" (needs
    openmp_available). Returns a dict with arrays var, cvar and tail_size (one
    entry per confidence), the P&L mean and standard deviation and the standard
    error of the mean. With importance_sampling the P&L moments are NaN, as in
    the C++ library.
    """
    return _core.simulate_risk(
        np.asarray(spots, dtype=float),
        np.asarray(drifts, dtype=float),
        np.asarray(vols, dtype=float),
        np.asarray(correlation, dtype=float),
        float(horizon),
        np.asarray(positions, dtype=float),
        int(paths),
        int(seed),
        np.asarray(confidences, dtype=float),
        antithetic,
        importance_sampling,
        shift_mixture,
        int(threads),
        backend,
    )


def delta_normal_tail_risk(
    spots, drifts, vols, correlation, horizon: float, positions,
    confidences: Sequence[float] = (0.99,),
) -> dict:
    """Delta-normal (Gaussian) VaR and CVaR of the same book, in closed form.

    The P&L is approximated as normal with the mean and variance of the
    linearised book; for short horizons the Monte Carlo VaR converges to it.
    Returns a dict with arrays var and cvar.
    """
    return _core.delta_normal_tail_risk(
        np.asarray(spots, dtype=float),
        np.asarray(drifts, dtype=float),
        np.asarray(vols, dtype=float),
        np.asarray(correlation, dtype=float),
        float(horizon),
        np.asarray(positions, dtype=float),
        np.asarray(confidences, dtype=float),
    )
