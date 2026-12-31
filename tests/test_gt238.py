from pathlib import Path
import runpy
import unittest
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parents[1] / "development/gt238"
api = runpy.run_path(str(folder / "hybrid.py"))


class Hybrid(unittest.TestCase):
    def test_innovation_timing(self):
        actual = np.array([3., 6., 9., 12.])
        pred = np.array([1., 2., 3., 4.])
        np.testing.assert_equal(api["delayed_error"](actual, pred, 2), [np.nan, np.nan, 8., 10.])
        with self.assertRaises(ValueError):
            api["delayed_error"](actual, pred, 0)

    def test_future_cannot_change_forecast(self):
        t = api["api"]["inputs"]()
        k = api["CUT"] + 2000
        for on in (False, True):
            full = list(api["rolling"](t, on))
            prefix = list(api["rolling"](t.iloc[:k], on))
            self.assertEqual(len(prefix), 6)
            for a, b in zip(full, prefix):
                np.testing.assert_allclose(a[2][api["CUT"]:k], b[2][api["CUT"]:], atol=1e-10, rtol=0)

    def test_fit_boundary(self):
        cut = api["CUT"]
        x = np.arange(cut+100, dtype=float)
        y = np.sin(x)
        pred = np.zeros_like(y)
        before, n = api["correct"](x[:, None], y, pred, 60)
        y[cut:] = 1e6
        after, _ = api["correct"](x[:, None], y, pred, 60)
        self.assertEqual(n, cut-60)
        np.testing.assert_array_equal(before, after)

    def test_archive_and_controls(self):
        result = api["study"]()
        pd.testing.assert_frame_equal(result, pd.read_csv(folder/"scores.csv"),
                                      check_exact=False, atol=1e-6, rtol=1e-7)
        self.assertTrue(result.train_rescale.eq(result.train_hybrid).all())
        prior = pd.read_csv(folder.parent/"gt237/residuals.csv")
        keys = ["channel", "lead", "final_on"]
        ref = prior[prior.axis == "total"].set_index(keys)
        self.assertEqual(len(result), 144)
        for key, block in result.groupby(keys + ["method"]):
            s = block.set_index("group")
            pieces = s.loc[["crossing", "no_crossing"]]
            self.assertEqual(s.loc["all","n"], pieces.n.sum())
            self.assertAlmostEqual(s.loc["all","mae"], np.average(pieces.mae, weights=pieces.n))
            if key[-1] in ("physical", "persistence"):
                col = "split_mae" if key[-1] == "physical" else "persistence"
                self.assertAlmostEqual(s.loc["all","mae"], ref.loc[key[:3], col])
