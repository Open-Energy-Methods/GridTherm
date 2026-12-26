from pathlib import Path
import runpy
import unittest
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parents[1] / "development/gt236"
api = runpy.run_path(str(folder / "study.py"))


class Calibration(unittest.TestCase):
    def test_synthetic_recovery(self):
        x = np.zeros((600, 3))
        x[:, 0] = 15
        x[100:500, 1] = 1
        x[200:400, 2] = .25
        for oil in (True, False):
            p = np.array([30., 2., 8., 50.])
            y = [15.]
            for value in api["target"](p, x[:-1], oil):
                y.append(value + (y[-1]-value)*np.exp(-1/30))
            fitted, diag = api["fit"](x, np.array(y), oil)
            self.assertEqual(diag["rank"], 4)
            np.testing.assert_allclose(fitted, p, atol=1e-5)

    def test_origin_information(self):
        t = api["inputs"]()
        k = 14000
        full = api["features"](t, (0, 0), False)
        np.testing.assert_array_equal(full[:k], api["features"](t.iloc[:k], (0, 0), False))
        p = np.array([[60., 0, 0, 0]]*3)
        result = api["forecast"](p, np.array([[10., 0, 0]]), np.array([[20., 25., 30.]]), 60)
        np.testing.assert_allclose(result[0], 10 + np.array([10, 15, 20])/np.e)

    def test_reproduction(self):
        fits, scores = api["study"]()
        self.assertEqual((len(fits), len(scores)), (27, 162))
        for name, table in (("fits", fits), ("scores", scores)):
            pd.testing.assert_frame_equal(table, pd.read_csv(folder / (name+".csv")),
                                          check_exact=False, rtol=2e-4, atol=2e-4)
