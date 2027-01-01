"""Reconcile every point and verify that solver outages never produce dispatch."""
from pathlib import Path
import json
import runpy
import numpy as np
import pandas as pd
from gridtherm.cigre_mv import Topology, circuit, solve

folder = Path(__file__).resolve().parents[1] / "development/gt240"
api = runpy.run_path(str(folder / "stress.py"))


def test_external_inventory():
    cases = api["CASES"]
    records = json.loads((folder/"stress.json").read_text())
    points = json.loads((folder/"points.json").read_text())
    df = pd.read_csv(folder/"comparison.csv")
    assert [r["case"] for r in records] == list(cases)
    assert [r["hours"] for r in records] == [8]*10 + [0]
    keys = [(c, h) for c in cases[:-1] for h in range(8)]
    assert list(zip(df.case, df.hour)) == keys == [(r["case"], r["hour"]) for r in points]
    assert df.passed.eq(True).all()
    for col in ("voltage_pu", "current_pu", "p_mw", "q_mvar"):
        limit = 1e-6 if col.endswith("pu") else 1e-5
        assert df[col].between(0, limit, inclusive="left").all()
    minimum = 1.
    for point in points:
        top = api["scenario"](point["case"])[2][point["hour"]]
        assert point["outage"] == (not all(top.transformers))
        s = np.array(point["p"]) + 1j*np.array(point["q"])
        r = solve(s, top)
        assert r["ok"] and r["balance"] < 1e-6
        if point["case"] == "export":
            assert r["slack"].real < 0
        minimum = min(minimum, min(r["vm"][circuit(top).ids]))
    assert .95 <= minimum < .96


def test_injected_failure():
    result, samples = api["simulate"]("unavailable")
    assert result["status"] == "rejected_solver_outage" and samples == []
