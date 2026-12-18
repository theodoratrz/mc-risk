"""Tests of the VaR backtest (no services; the engine tests need an mcr_risk
binary: $MCR_RISK, or ../build/mcr_risk from the repository's own build)."""

import math
import os
import shutil
import unittest
from pathlib import Path
from statistics import NormalDist

from mcrpipe import backtest as bt

REPO = Path(__file__).resolve().parents[2]
SNAPSHOT = REPO / "data/fx/h10_daily_2021-12-01_2026-11-30.csv"
FX_JOB = REPO / "examples/fx-book.job"
PER_USD = {"JPY", "CHF", "CAD", "SEK"}


def find_mcr_risk() -> str | None:
    for c in (os.environ.get("MCR_RISK"), str(REPO / "build/mcr_risk"), "mcr_risk"):
        if c and (Path(c).is_file() or shutil.which(c)):
            return c
    return None


MCR_RISK = find_mcr_risk()


def job_values(text: str, key: str) -> list[list[float]]:
    return [[float(x) for x in line.split()[1:]] for line in text.splitlines()
            if line.split()[:1] == [key]]


class Statistics(unittest.TestCase):
    def test_tail_size_matches_mcr(self):
        # mcr::tail_size: ceil(n (1 - alpha)) with alpha read as a decimal.
        self.assertEqual(bt.tail_size(250, 0.99), 3)
        self.assertEqual(bt.tail_size(1_000_000, 0.99), 10_000)  # not 10,001
        self.assertEqual(bt.tail_size(100, 0.95), 5)
        self.assertEqual(bt.tail_size(10, 0.99), 1)

    def test_kupiec(self):
        # Exactly the expected rate: the likelihood ratio is 0.
        self.assertAlmostEqual(bt.kupiec_p(10, 1000, 0.01), 1.0, places=12)
        # No breach in 250 days at 1%: LR = -500 ln 0.99, and for one degree of
        # freedom P(chi2 > LR) = 2 (1 - Phi(sqrt(LR))).
        lr = -500 * math.log(0.99)
        expected = 2 * (1 - NormalDist().cdf(math.sqrt(lr)))
        self.assertAlmostEqual(bt.kupiec_p(0, 250, 0.01), expected, places=12)
        self.assertAlmostEqual(expected, 0.02498, places=5)
        # Far too many breaches is rejected; a few too many is not.
        self.assertLess(bt.kupiec_p(25, 1000, 0.01), 1e-4)
        self.assertGreater(bt.kupiec_p(12, 1000, 0.01), 0.5)

    def test_basel_zone(self):
        self.assertEqual([bt.basel_zone(x) for x in (0, 4, 5, 9, 10)],
                         ["green", "green", "yellow", "yellow", "red"])

    def test_historical_var_is_the_mcr_order_statistic(self):
        cal = bt.Calibration([100.0], [0.1], [[1.0]])
        returns = [[math.log(1 + x / 100)] for x in range(-5, 245)]  # P&L -5..244 for 1 unit
        # 250 values at 99%: the 3rd worst, -3, so VaR 3.
        self.assertAlmostEqual(bt.historical_var(cal, [1.0], returns, 0.99), 3.0, places=9)


@unittest.skipUnless(SNAPSHOT.exists(), "needs the repository's data/fx snapshot")
class Snapshot(unittest.TestCase):
    def setUp(self):
        self.prices = bt.read_prices(SNAPSHOT, PER_USD)

    def test_reads_and_inverts(self):
        p = self.prices
        self.assertEqual(p.names, ["EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "SEK"])
        self.assertEqual(len(p.dates), 1249)
        self.assertEqual(p.sha256,
                         "d80b6983195f0b6a3c8225ed8a1d1ffe653252c25bef52f61f94ff99221424a7")
        self.assertEqual(p.rows[0][0], 1.1323)          # EUR, USD per unit as quoted
        self.assertEqual(p.rows[0][2], 1 / 112.82)      # JPY, inverted to USD per yen

    @unittest.skipUnless(FX_JOB.exists(), "needs examples/fx-book.job")
    def test_calibration_matches_mcr_calibrate(self):
        # examples/fx-book.job is mcr_calibrate (mcr::calibrate_gbm) on the whole
        # snapshot; the backtest's calibration must agree up to rounding.
        job = FX_JOB.read_text()
        cal = bt.calibrate(self.prices.rows)
        assets = job_values(job, "asset")
        for (spot, drift, vol), s, v in zip(assets, cal.spots, cal.vols):
            self.assertAlmostEqual(s / spot, 1, places=12)
            self.assertAlmostEqual(v / vol, 1, places=12)
            self.assertEqual(drift, 0)
        for row, mine in zip(job_values(job, "correlation"), cal.correlation):
            for a, b in zip(row, mine):
                self.assertAlmostEqual(a, b, places=12)


@unittest.skipUnless(MCR_RISK and SNAPSHOT.exists(), "needs mcr_risk and the snapshot")
class Engine(unittest.TestCase):
    def test_engine_var_near_delta_normal_and_thread_independent(self):
        prices = bt.read_prices(SNAPSHOT, PER_USD)
        cal = bt.calibrate(prices.rows[-251:])
        q = [1e6 / s for s in cal.spots]
        job = bt.job_text(cal, q, 100_000, 7, 0.99)
        var = bt.engine_var(MCR_RISK, job, 1)
        # The delta-normal VaR of the same book: the engine's one-day VaR is within 2% of it.
        var_q = sum(q[i] * cal.spots[i] * cal.vols[i] * q[j] * cal.spots[j] * cal.vols[j]
                    * cal.correlation[i][j] for i in range(len(q)) for j in range(len(q)))
        dn = 2.3263478740408408 * math.sqrt(var_q / bt.DAYS_PER_YEAR)
        self.assertAlmostEqual(var / dn, 1, delta=0.02)
        # Same job, same seed, any thread count: the same bits.
        self.assertEqual(bt.engine_var(MCR_RISK, job, 3), var)

    def test_run_on_a_short_history(self):
        prices = bt.read_prices(SNAPSHOT, PER_USD)
        short = bt.Prices(prices.names, prices.dates[:261], prices.rows[:261], prices.sha256)
        result = bt.run(short, window=250, confidence=0.99, notional=1e6, paths=20_000,
                        seed=1, mcr_risk=MCR_RISK, jobs=2, threads=1)
        gbm, hist = result.models
        self.assertEqual([m.model for m in result.models], ["gbm", "historical"])
        self.assertEqual(len(gbm.days), 10)
        self.assertEqual([d.date for d in gbm.days], prices.dates[251:261])
        for g, h in zip(gbm.days, hist.days):
            self.assertEqual(g.pnl, h.pnl)            # same book, same day
            self.assertGreater(g.var, 0)
            self.assertGreater(h.var, 0)
            self.assertEqual(g.breach, -g.pnl > g.var)
        # Day one tests the P&L from the window's last date to the next.
        t = 250
        pnl = sum(1e6 / prices.rows[t][i] * (prices.rows[t + 1][i] - prices.rows[t][i])
                  for i in range(7))
        self.assertAlmostEqual(gbm.days[0].pnl, pnl, places=6)
        s = result.summary(gbm)
        self.assertEqual(s["days"], 10)
        self.assertAlmostEqual(s["expected"], 0.1)


if __name__ == "__main__":
    unittest.main()
