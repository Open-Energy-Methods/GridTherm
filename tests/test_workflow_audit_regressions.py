import runpy
import sys
from pathlib import Path
import pandas as pd
import pytest
import gridtherm.workflow as w


def test_inconsistent_internal_energy(monkeypatch):
    replay = w.replay_mpc
    def corrupt(*a, **k):
        rows = replay(*a, **k)
        for r in rows:
            r["ens"] = 0.0
        return rows
    monkeypatch.setattr(w, "replay_mpc", corrupt)
    with pytest.raises(RuntimeError, match="unserved energy mismatch"):
        w.replay(w.Scenario(hours=4, warmup=1, outage="T1"))


def test_negative_shortage(tmp_path):
    record = w.replay(w.Scenario(hours=3, warmup=0))
    record["rows"][0]["ens_mwh"] = -9e-7
    path = tmp_path / "run.json"
    w.export(record, path)
    with pytest.raises(ValueError):
        w.audit(path)


def test_composite_labels(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runner = runpy.run_path(str(root / "development/gt233/annual.py"))
    tags = pd.Series(["shortened", "shortened_refined", "shortened_repair_refined",
                      "base_refined", "base", "ranked"])
    assert runner["shortened_count"](tags) == 3
