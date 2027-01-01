from pathlib import Path
import runpy

import numpy as np
import pytest

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "development/gt241/analyse.py"))


def test_reproduce_figures_and_incidents():
    api["check"]()


def test_matched_means_and_years():
    results = api["contrasts"](*api["read_panels"]())
    for name, changes, fewer in [
        ("refined", [-50.355793, 24.75, -.9375, -51.578319], 5),
        ("adaptive", [-41.658495, 17.125, -2.0625, -42.746604], 7),
    ]:
        d = results[name]
        np.testing.assert_allclose(d.mean(), changes, atol=1e-6, rtol=0.)
        assert (d.ens < 0).all() and (d.lole > 0).all()
        assert (d.above_1 < 0).sum() == fewer


@pytest.mark.parametrize("column", ["common_sha", "schedule_sha"])
def test_reject_unmatched(column):
    original, matched = api["read_panels"]()
    matched.loc[0, column] = "changed"
    with pytest.raises(ValueError, match="pairing"):
        api["contrasts"](original, matched)


def test_reject_duplicate():
    original, matched = api["read_panels"]()
    matched.iloc[0] = matched.iloc[1]
    with pytest.raises(ValueError, match="duplicated"):
        api["contrasts"](original, matched)


def test_report_bootstrap_table():
    """Catch transcription errors between the scored GT-234 archive and Table 1."""
    from decimal import Decimal, ROUND_HALF_UP
    import csv

    def fmt(number, signed=False):
        rounded = Decimal(number).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return format(rounded, "+f" if signed else "f")

    paper = api["PAPER"]
    source = (paper / "GridTherm_v1.0.1_Research_Report.tex").read_text(encoding="utf-8")
    keys = {"ens": "ENS (MWh)", "lole": "$H(10^{-6})$", "above_001": "$H(0.01)$",
            "above_01": "$H(0.1)$", "above_1": "$H(1)$"}
    with (api["HERE"].parent / "gt234/summary.csv").open(newline="") as stream:
        table = {(r["mode"], r["metric"]): r for r in csv.DictReader(stream)}
    for metric, label in keys.items():
        row = next(line for line in source.splitlines() if line.startswith(label))
        for index, mode in enumerate(("refined", "adaptive"), 1):
            values = table[mode, metric]
            interval = "[" + fmt(values["low"]) + "," + fmt(values["high"]) + "]"
            assert fmt(values["mean"], True) + r"\;" + interval in row.split("&")[index]
