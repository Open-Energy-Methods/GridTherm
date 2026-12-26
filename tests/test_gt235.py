from pathlib import Path
import runpy
import unittest
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parents[1] / "development/gt235"
api = runpy.run_path(str(folder / "benchmark.py"))


class Transient(unittest.TestCase):
    def test_equilibrium_and_cooling(self):
        step = api["advance"]
        np.testing.assert_allclose(step(80, 18.04, 20, 1, True), [80, 18.04])
        np.testing.assert_allclose(step(80, 10, 20, 0, False, 8),
                                   [20 + 60*np.exp(-8/180), 10/np.e])
        with self.assertRaises(ValueError):
            step(80, 10, 20, -1, True)

    def test_causal(self):
        frame = pd.DataFrame(dict(top_oil_c=[20, 90], lv_hot_c=[21, 99],
                                  hv_hot_c=[22, 99], ambient_c=[20, 30], power_mva=[40, 0]))
        expected = api["replay"](frame, [True, False])
        frame.iloc[1] = 0
        np.testing.assert_array_equal(api["replay"](frame, [True, False]), expected)

    def test_archive(self):
        pd.testing.assert_frame_equal(api["benchmark"](), pd.read_csv(folder / "results.csv"),
                                      check_exact=False, atol=1e-6, rtol=0)
