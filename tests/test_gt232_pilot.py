"""Audit the archived pilot without requiring a controller to win."""
import csv
import math
from itertools import product
from pathlib import Path


def test_complete_timing_panel():
    path = Path(__file__).resolve().parents[1] / "development/gt232/pilot.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    policies = ["adaptive", "refined", "ranked"]
    regimes = ["sampled", "stress"]
    assert len(rows) == 6
    assert {(r["mode"], r["latency"]) for r in rows} == set(product(policies, regimes))
    assert len({r["common_sha"] for r in rows}) == 1
    assert len({r["schedule_sha"] for r in rows}) == 2
    for regime in regimes:
        assert len({(r["schedule_sha"], r["missing"], r["delayed"])
                    for r in rows if r["latency"] == regime}) == 1
    for r in rows:
        assert (r["kind"], r["seed"], r["event"], r["hours"]) == ("window", "45899", "200", "72")
        assert int(r["over"]) == int(r["over_margin"]) == 0
        counts = [int(r[k]) for k in ("lole", "above_001", "above_01", "above_1")]
        assert 72 >= counts[0] >= counts[1] >= counts[2] >= counts[3] >= 0
        assert 0 <= float(r["peak"]) <= float(r["ens"]) + 1e-7
        assert 0 < float(r["wall_s"]) < math.inf
