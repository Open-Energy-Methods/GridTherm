"""Contract tests for the supported short replay and schema."""
import json
import subprocess
import sys
import pytest

from gridtherm.workflow import Scenario, replay, export, audit


@pytest.mark.parametrize("policy", ["ranked", "refined", "adaptive"])
def test_round_trip(tmp_path, policy):
    path = tmp_path / "run.json"
    r = replay(Scenario(hours=4, warmup=1, outage="T1"), policy)
    assert r["schema"] == 1 and r["policy"] == policy
    assert [row["scored"] for row in r["rows"]] == [False, True, True, True]
    assert r["ens_mwh"] == sum(row["ens_mwh"] for row in r["rows"][1:]) > 0
    assert r["shortage_hours"] == sum(row["ens_mwh"] > 1e-6 for row in r["rows"][1:])
    export(r, path)
    with pytest.raises(FileExistsError):
        export({}, path)
    assert audit(path)
    r["rows"][0]["soc_mwh"] += .001
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        audit(path)


def test_schema(tmp_path):
    path = tmp_path / "evidence"
    r = replay(Scenario(hours=1, warmup=0, telemetry="blackout", outage="line"), "ranked")
    for bad in (dict(r, schema=True), dict(r, extra=True), dict(r, rows=[]),
                dict(r, ens_mwh=float("nan")), dict(r, scenario={}), {}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            audit(path)
    path.write_text('{"schema":1,"schema":1}')
    with pytest.raises(ValueError, match="duplicate"):
        audit(path)
    path.unlink()
    with pytest.raises(ValueError):
        export({"a": float("inf")}, path)
    assert not path.exists()


@pytest.mark.parametrize("options", [dict(hours=169), dict(hours=True), dict(warmup=8),
    dict(seed=-1), dict(seed=2**31), dict(telemetry=None), dict(weather="wet"),
    dict(outage="T2"), dict(hours=0), dict(warmup=-1)])
def test_bad_options(options):
    with pytest.raises(ValueError):
        Scenario(**options)


def test_policy_and_optimization():
    with pytest.raises(ValueError):
        replay(Scenario(), "unknown")
    run = subprocess.run([sys.executable, "-O", "-c",
        "from gridtherm.workflow import Scenario,replay; replay(Scenario())"],
        text=True, capture_output=True)
    assert run.returncode and "run with Python assertions enabled" in run.stderr
