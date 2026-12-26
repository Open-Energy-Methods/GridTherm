import csv
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_shortage_thresholds import PANEL, audit


class ThresholdAudit(unittest.TestCase):
    def test_archived_counts(self):
        self.assertEqual(audit(), {
            1e-6: dict(ranked=728, refined=857, adaptive=817),
            0.01: dict(ranked=728, refined=856, adaptive=814),
            0.1: dict(ranked=728, refined=828, adaptive=776),
            1.0: dict(ranked=710, refined=692, adaptive=686),
        })

    def test_corrupted_aggregates(self):
        for file, field in [("month", "ENS"), ("paired_shortage_thresholds", "both_shortage"),
                            ("summary", "seed"), ("month", "duplicate")]:
            with self.subTest(field=field), TemporaryDirectory() as temp:
                root = Path(temp) / "panel"
                shutil.copytree(PANEL, root)
                path = root / "45903" / (file + ".csv")
                with path.open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                if field == "duplicate":
                    rows.append(rows[0])
                else:
                    rows[0][field] = "999999"
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    audit(root)
