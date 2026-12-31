from pathlib import Path
import runpy
import unittest
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parents[1] / "development/gt239"
api = runpy.run_path(str(folder / "intervals.py"))


class IntervalAudit(unittest.TestCase):
    def test_exact_maturity_and_quantile(self):
        y = np.arange(800, dtype=float)
        r = api["radius"](y, np.zeros_like(y), 60)
        self.assertTrue(np.isnan(r[778]))
        self.assertEqual(r[779], 60 + 648)
        self.assertEqual(r[780], 61 + 648)
        with self.assertRaises(ValueError):
            api["mature"](y, y, 0)

    def test_causal_fallback(self):
        y = np.arange(1000, dtype=float)
        f = y+60
        f[810] = np.nan
        point, why = api["fallback"](y, f, 60)
        self.assertEqual(why[118], "warmup")
        self.assertEqual(why[119], "hybrid")
        self.assertEqual(why[810], "missing")
        self.assertEqual(point[810], y[810])
        self.assertEqual(why[870], "warmup")
        self.assertEqual(api["fallback"](y, y, 60)[1][-1], "recent_loss")
        r = api["radius"](y, point, 60)
        y[815:] += 100
        f[815:] -= 50
        changed, reason = api["fallback"](y, f, 60)
        np.testing.assert_array_equal(changed[:815], point[:815])
        np.testing.assert_array_equal(reason[:815], why[:815])
        np.testing.assert_equal(api["radius"](y, changed, 60)[:815], r[:815])

    def test_replay(self):
        d = api["evaluate"](api["hybrid"]["api"]["inputs"]())
        pd.testing.assert_frame_equal(d, pd.read_csv(folder/"scores.csv"),
                                      check_exact=False, atol=1e-6, rtol=1e-7)
        self.assertEqual(len(d), 108)
        for key, block in d.groupby(["final_on", "channel", "lead", "method"]):
            s = block.set_index("group")
            total = s.loc["all"]
            parts = s.loc[["crossing", "stable"]]
            self.assertEqual(s.loc["crossing", "n"], 2*key[2])
            for k in ("n", "above", "below", "fallback_count"):
                self.assertEqual(total[k], parts[k].sum())
            for k in ("coverage", "mae", "mean_width", "interval_score"):
                self.assertAlmostEqual(total[k], np.average(parts[k], weights=parts.n))
            self.assertAlmostEqual(total.coverage, 1-(total.above+total.below)/total.n)
