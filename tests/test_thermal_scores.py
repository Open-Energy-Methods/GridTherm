import runpy
import unittest
from pathlib import Path

score = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/thermal_scores.py"))["score"]


class ThermalScores(unittest.TestCase):
    def setUp(self):
        self.data = ["top_oil", [0, 60, 120], [40, 45, 45], [41, 42, 46],
                     [40, 41, 45], [42, 43, 47]]

    def test_peak_and_interval(self):
        self.assertEqual(score(*self.data), dict(channel="top_oil", samples=3,
            bias_c=-1/3, mae_c=5/3, worst_underprediction_c=3,
            observed_peak_error_c=-3, peak_lag_s=60, coverage=2/3, mean_width_c=2))

    def test_probe(self):
        self.data[0] = "direct_winding_probe"
        self.data[3] = [41, 46, 46]
        self.assertEqual(score(*self.data)["worst_underprediction_c"], 0)

    def test_reject_invalid(self):
        for i, bad in [(0, "assumed_hotspot"), (1, [0, 60, 60]), (1, [0, 60, 180]),
                       (2, [1, float("nan"), 2]), (3, [1]), (4, [43, 41, 45])]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score(*self.data[:i], bad, *self.data[i+1:])
