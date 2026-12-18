"""Tests of the mcrisk bindings: run with python -m unittest discover -s python/tests."""

import math
import unittest

import numpy as np

import mcrisk

SPOTS = [100.0, 50.0, 80.0]
DRIFTS = [0.05, 0.03, 0.04]
VOLS = [0.2, 0.3, 0.25]
CORR = [[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]]
POSITIONS = [10.0, -20.0, 15.0]


class SimulateRisk(unittest.TestCase):
    def run_risk(self, **kw):
        args = dict(horizon=10 / 252, positions=POSITIONS, paths=200_000, seed=7,
                    confidences=[0.95, 0.99])
        args.update(kw)
        return mcrisk.simulate_risk(SPOTS, DRIFTS, VOLS, CORR, **args)

    def test_same_bits_for_any_thread_count(self):
        base = self.run_risk(threads=1)
        for n in (2, 3, 8):
            r = self.run_risk(threads=n)
            np.testing.assert_array_equal(r["var"], base["var"])
            np.testing.assert_array_equal(r["cvar"], base["cvar"])
            self.assertEqual(r["pnl_mean"], base["pnl_mean"])

    def test_openmp_backend_matches_threads(self):
        if not mcrisk.openmp_available:
            with self.assertRaises(ValueError):
                self.run_risk(backend="openmp")
            self.skipTest("built without OpenMP")
        a, b = self.run_risk(threads=4), self.run_risk(threads=4, backend="openmp")
        np.testing.assert_array_equal(a["var"], b["var"])
        np.testing.assert_array_equal(a["cvar"], b["cvar"])

    def test_result_shape(self):
        r = self.run_risk()
        self.assertEqual(r["var"].shape, (2,))
        self.assertTrue(np.all(r["cvar"] >= r["var"]))
        self.assertTrue(r["var"][1] > r["var"][0])
        self.assertEqual(r["tail_size"], [10_000, 2_000])

    def test_converges_to_delta_normal_at_short_horizon(self):
        # Over one hundredth of a day the lognormal P&L is very nearly normal:
        # the C++ suite measures VaR within 0.5% of the closed form there.
        h = 0.01 / 252
        mc = self.run_risk(horizon=h, paths=1_000_000, threads=0)
        dn = mcrisk.delta_normal_tail_risk(SPOTS, DRIFTS, VOLS, CORR, h, POSITIONS, [0.95, 0.99])
        np.testing.assert_allclose(mc["var"], dn["var"], rtol=0.01)
        np.testing.assert_allclose(mc["cvar"], dn["cvar"], rtol=0.01)

    def test_importance_sampling_agrees(self):
        plain = self.run_risk(paths=1_000_000, confidences=[0.999])
        shifted = self.run_risk(paths=200_000, confidences=[0.999], importance_sampling=True)
        self.assertTrue(math.isnan(shifted["pnl_mean"]))
        np.testing.assert_allclose(shifted["var"], plain["var"], rtol=0.03)

    def test_bad_input_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.run_risk(confidences=[1.5])
        with self.assertRaises(ValueError):
            self.run_risk(paths=1001, antithetic=True)
        with self.assertRaises(ValueError):
            mcrisk.simulate_risk(SPOTS, DRIFTS, VOLS[:2], CORR, 0.1, POSITIONS, 1000, 1)
        with self.assertRaises(ValueError):
            self.run_risk(backend="cuda")


class DeltaNormal(unittest.TestCase):
    def test_single_asset_closed_form(self):
        # One unit of a zero-drift asset: P&L sd is S*sigma*sqrt(h) to first
        # order, so 99% VaR is 2.326... standard deviations.
        r = mcrisk.delta_normal_tail_risk([100.0], [0.0], [0.2], [[1.0]], 1.0, [1.0], [0.99])
        self.assertAlmostEqual(r["var"][0], 20.0 * 2.3263478740408408, places=9)

    def test_rejects_wrong_position_count(self):
        with self.assertRaises(ValueError):
            mcrisk.delta_normal_tail_risk(SPOTS, DRIFTS, VOLS, CORR, 0.1, [1.0], [0.99])


class CalibrateGbm(unittest.TestCase):
    def test_recovers_known_parameters(self):
        rng = np.random.default_rng(3)
        n, dt = 20_000, 1 / 252
        vols = np.array(VOLS)
        cov = np.array(CORR) * np.outer(vols, vols) * dt
        mu = (np.array(DRIFTS) - 0.5 * vols**2) * dt
        r = rng.multivariate_normal(mu, cov, size=n)
        prices = np.vstack([SPOTS, SPOTS * np.exp(np.cumsum(r, axis=0))])
        cal = mcrisk.calibrate_gbm(prices)
        self.assertEqual(cal["observations"], n)
        np.testing.assert_allclose(cal["spots"], prices[-1], rtol=1e-12)
        np.testing.assert_allclose(cal["vols"], vols, rtol=0.02)
        np.testing.assert_allclose(cal["correlation"], CORR, atol=0.02)
        self.assertEqual(cal["correlation"].shape, (3, 3))

    def test_rejects_non_positive_prices(self):
        with self.assertRaises(ValueError):
            mcrisk.calibrate_gbm([[1.0, 2.0], [0.0, 2.0], [1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
