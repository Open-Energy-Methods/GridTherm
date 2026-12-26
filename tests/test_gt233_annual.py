import csv
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "development/gt233"
compare = runpy.run_path(str(ROOT / "compare.py"))["compare"]


def panel():
    with (ROOT / "annual.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_annual_pairs():
    pairs = compare(panel())
    assert len(pairs) == 4
    with (ROOT / "paired.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {k: str(v) for k, v in row.items()} for row in pairs
        ]


@pytest.mark.parametrize("column,value", [
    ("common_sha", "changed"), ("schedule_sha", "changed"),
    ("over_margin", "1"), ("above_1", "8761"), ("tags", "{}"),
    ("credited_all", "nan"), ("seed", "45906"),
])
def test_bad_panel(column, value):
    rows = panel()
    rows[0][column] = value
    with pytest.raises(ValueError):
        compare(rows)


def test_missing_or_duplicate_path():
    rows = panel()
    for bad in (rows[:-1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="incomplete block"):
            compare(bad)
