from pathlib import Path
import runpy
import unittest
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "development"
api = runpy.run_path(str(root / "gt237/diagnose.py"))


class Diagnostics(unittest.TestCase):
    def test_replay_and_partitions(self):
        d = api["diagnose"]()
        pd.testing.assert_frame_equal(d, pd.read_csv(root / "gt237/residuals.csv"),
                                      check_exact=False, atol=1e-6, rtol=1e-7)
        old = pd.read_csv(root / "gt236/scores.csv").query("o1 == 0 and o4 == 0")
        keys = ["final_on", "channel", "lead"]
        ref = old.set_index(keys)
        self.assertEqual(len(d.groupby(keys)), 12)
        for key, block in d.groupby(keys):
            row = ref.loc[key]
            for axis in ("trend", "load", "total"):
                parts = block[block["axis"] == axis]
                self.assertEqual(parts.n.sum(), row.n)
                for col in ("bias", "mae"):
                    self.assertAlmostEqual(np.average(parts[col], weights=parts.n), row[col], places=6)

    def test_direction_recovery(self):
        x = np.zeros((120, 3))
        start = np.tile([-1., 1.], 30)
        end = start*np.exp(-60/np.where(start < 0, 100., 200.))
        fits = api["direction_fit"](x, np.r_[start, end], [1, 0, 0, 0])
        np.testing.assert_allclose(fits[:2], [(200, 30), (100, 30)])
        with self.assertRaises(ValueError):
            api["direction_fit"](x, np.zeros(120), [1, 0, 0, 0])
