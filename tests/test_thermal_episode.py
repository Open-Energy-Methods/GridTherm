from pathlib import Path
import hashlib
import runpy
import unittest

evaluate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/thermal_episode.py"))["evaluate"]
DATA = b"""elapsed_s,ambient_c,load_pu,cooling,tap,observed_c,model_c,lower_c,upper_c,baseline_c
0,20,1,A,1,40,90,30,95,90
60,20,1,A,1,43,42,41,44,40
120,20,1,A,1,45,46,43,47,44
"""


def check(raw=DATA, **changes):
    meta = dict(sha256=hashlib.sha256(raw).hexdigest(), channel="top_oil", step_s=60,
                asset="synthetic", source="fixture", calibration="fixture", location="oil",
                protocol="test", rights="fixture", analysis_allowed=True, lineage_reviewed=True,
                untouched=True, protocol_frozen=True)
    return evaluate(raw, {**meta, **changes})


class Episode(unittest.TestCase):
    def test_alignment(self):
        r = check()
        self.assertEqual(r["samples"], 2)
        self.assertEqual(r["mae_c"], 1)
        self.assertEqual(r["persistence_mae_c"], 2.5)
        self.assertEqual(r["mae_minus_baseline_c"], -1)
        self.assertEqual(r["coverage"], 1)

    def test_screen(self):
        for change in (dict(untouched=False), dict(analysis_allowed="yes"), dict(sha256="bad"),
                       dict(protocol_frozen=False), dict(lineage_reviewed=False), dict(location=" ")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(**change)

    def test_invalid_series(self):
        for a,b in [(b"120,", b"180,"), (b"60,20", b"0,20"), (b"43,42", b"nan,42"),
                    (b"A,1,43", b"B,1,43"), (b"41,44", b"45,44"), (b"1,45,46", b"2,45,46")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                check(DATA.replace(a,b))
