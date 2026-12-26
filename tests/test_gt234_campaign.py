import csv
from pathlib import Path
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[1] / "development"
analyze = runpy.run_path(str(ROOT / "gt234/analyze.py"))["analyze"]


def test_block_bootstrap_and_pairing():
    with (ROOT / "gt233/annual.csv").open(newline="") as stream:
        pilot = list(csv.DictReader(stream))
    rows = [dict(r, seed=str(s), common_sha=str(s)) for s in range(45907, 45923, 2)
            for r in pilot]
    pairs, summary = analyze(rows)
    assert len(pairs) == 32
    assert (summary.low == summary.high).all()
    with pytest.raises(ValueError):
        analyze(rows[:-1])
    rows[0]["schedule_sha"] = "alien"
    with pytest.raises(ValueError):
        analyze(rows)


def test_archived_campaign_reproduces():
    import pandas as pd
    folder = ROOT / "gt234"
    with (folder / "campaign.csv").open(newline="") as stream:
        pairs, summary = analyze(list(csv.DictReader(stream)))
    for table, name in [(pairs, "paired"), (summary, "summary")]:
        pd.testing.assert_frame_equal(table, pd.read_csv(folder / (name + ".csv")),
                                      check_exact=False, atol=1e-8, rtol=0)
