"""Tests of the report parser (no services needed): python -m unittest discover tests"""

import math
import unittest

from mcrpipe import report

PLAIN = """pnl.count 2000000
pnl.mean 0x1.f59a18f12166fp+0 1.9593825901696638
pnl.variance 0x1.27032a610fdd1p+9 590.02473080896937
mean_std_error 0x1.19690bf827b8cp-6 0.017175924004387208
tail 0.98999999999999999 size 20000
  var 0x1.aa5256146e2c2p+5 53.290203246700472
  cvar 0x1.e7644e09cb6ccp+5 60.923976971169026
tail 0.999 size 2000
  var 0x1.19d570ee6823ap+6 70.458438611131811
  cvar 0x1.32277afa762ecp+6 76.538555062735838
shift_components 0
tail_values_kept 25435
"""

# Importance sampled: no plain moments, so the standard error is nan.
SHIFTED = """pnl.count 0
pnl.mean 0x0p+0 0
pnl.variance 0x0p+0 0
mean_std_error nan nan
tail 0.98999999999999999 size 3761010
  var 0x1.2b8f82610226dp+9 599.12116634945926
  cvar 0x1.7fed5d6d863bdp+9 767.8544136910856
shift_components 3
tail_values_kept 195980
"""


class ParseTest(unittest.TestCase):
    def test_values_come_from_the_hex_exactly(self):
        r = report.parse(PLAIN)
        self.assertEqual(r.paths, 2_000_000)
        self.assertEqual(r.mean.value, float.fromhex("0x1.f59a18f12166fp+0"))
        self.assertEqual(r.mean.value, 1.9593825901696638)
        self.assertEqual([t.confidence for t in r.tails], [0.99, 0.999])
        self.assertEqual(r.tails[1].size, 2000)
        self.assertEqual(r.tails[1].cvar.value, 76.538555062735838)
        self.assertEqual(r.tail_values_kept, 25435)
        self.assertEqual(r.raw, PLAIN)

    def test_importance_sampled_report(self):
        r = report.parse(SHIFTED)
        self.assertTrue(math.isnan(r.std_error.value))
        self.assertEqual(r.shift_components, 3)
        self.assertEqual(len(r.tails), 1)

    def test_bad_reports_are_refused(self):
        with self.assertRaises(ValueError):
            report.parse(PLAIN.replace("shift_components 0\n", ""))
        with self.assertRaises(ValueError):
            report.parse("tail 0.99 size 10\n  var 0x1p+0 1\n")


class HelpersTest(unittest.TestCase):
    def test_widen_list_from_merge_stderr(self):
        err = ("mcr_risk: the plan missed confidences 1; run every shard again with "
               "--widen 0,1 and merge with the same\n")
        self.assertEqual(report.widen_list(err), "0,1")
        self.assertIsNone(report.widen_list("mcr_risk: something else\n"))

    def test_job_value_skips_comments(self):
        job = "# paths 5 in a comment\nasset 100 0.05 0.2\npaths 2000  # trailing\nseed 42\n"
        self.assertEqual(report.job_value(job, "paths"), "2000")
        self.assertEqual(report.job_value(job, "seed"), "42")
        self.assertIsNone(report.job_value(job, "horizon"))


if __name__ == "__main__":
    unittest.main()
