"""Supported short synthetic GridTherm research replay, schema 1."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

from .cigre_der import inputs, ETA
from .cigre_gt228 import replay_mpc
from .cigre_mv import check, circuit
from .cigre_reliability import matrices, topology
from .thermal_gt224 import gains_for
from .thermal_gt226 import dispatch, experiment_inputs

__all__ = ["Scenario", "replay", "export", "audit"]


@dataclass(frozen=True)
class Scenario:
    seed: int = 240
    weather: str = "hot"
    hours: int = 8
    warmup: int = 2
    outage: str = "none"
    telemetry: str = "sampled"

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.seed, self.hours, self.warmup))
                or not 0 <= self.seed < 2**31 or not 1 <= self.hours <= 168
                or not 0 <= self.warmup < self.hours):
            raise ValueError("invalid seed, hours or warmup")
        if (self.weather not in ("hot", "cold", "mild")
                or self.outage not in ("none", "T1", "line")
                or self.telemetry not in ("sampled", "blackout")):
            raise ValueError("unknown scenario option")


def replay(scenario, policy="adaptive"):
    """Generate an empirical research record or raise on an uncertified run."""
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    if not isinstance(scenario, Scenario) or policy not in ("adaptive", "refined", "ranked"):
        raise ValueError("expected Scenario and a supported policy")
    n, w, seed = scenario.hours, scenario.warmup, scenario.seed
    d, g, _, a = inputs(scenario.weather, "none", seed, n)[:4]
    codes = np.zeros(n, dtype=np.int64)
    codes[w:w+4] = {"none": 0, "T1": 1, "line": 8}[scenario.outage]
    tops = [topology(int(c)) for c in codes]
    sensor = experiment_inputs(seed, "sampled", n, w)
    if scenario.telemetry == "blackout":
        sensor[-1][w:] = -1
    if policy == "ranked":
        f, s, _, z, _ = dispatch(gains_for(seed, -2), *sensor, 0, 1., a, d, g,
                                 *matrices(codes), True, True, np.array([4, 9]),
                                 w, 0., 0, 0., True, True)
        if f[:, 9].any() or z[:, [2, 10]].max() > 1e-7 or z[:, 5].any():
            raise RuntimeError("ranked certificate failed")
        steps = [(f[i, 0], z[i, 0], z[i, 1], f[i, 8], f[i, 6], f[i, 7],
                  "ranked", s[i], f[i, 13:15], f[i, 5]) for i in range(n)]
    else:
        raw = replay_mpc(d, g, tops, a, sensor, policy, warm=w)
        steps = [(r["ens"], r["oil"], r["hot"], r["soc"], r["charge"], r["discharge"],
                  r["status"], np.array([complex(r[f"p{k}"], r[f"q{k}"]) for k in range(1, 15)]),
                  [r["k0"], r["k1"]], r["renew_used"]) for r in raw]
    records = []
    previous = 0.
    for i, (ens, oil, hot, soc, ch, dis, status, demand, caps, renewable) in enumerate(steps):
        # Net nodal demand includes charging and excludes generation and discharge.
        balance_ens = d[i].real.sum() - demand.real.sum() - renewable + ch - dis
        if (not np.isfinite(balance_ens) or abs(ens - balance_ens) > 1e-6
                or not -1e-7 <= renewable <= g[i].sum() + 1e-7):
            raise RuntimeError(f"unserved energy mismatch at hour {i}")
        limits = circuit(tops[i]).limit.copy()
        limits[:4] = np.repeat(caps, 2)
        ac, bad = check(demand, tops[i], limits)
        if (bad or ac["balance"] > 1e-6 or oil > 94+1e-7 or hot > 109+1e-7
                or abs(soc-previous-ETA*ch+dis/ETA) > 1e-6 or not -1e-7 <= soc <= 6+1e-7
                or not -1e-7 <= ens <= d[i].real.sum()+1e-7):
            raise RuntimeError(f"invalid dispatch at hour {i}")
        previous = soc
        records.append(dict(hour=i, scored=i >= w, status=status, ens_mwh=float(ens),
                            oil_c=float(oil), hotspot_c=float(hot), soc_mwh=float(soc),
                            charge_mwh=float(ch), discharge_mwh=float(dis)))
    if len(records) != n:
        raise RuntimeError("incomplete replay")
    result = dict(schema=1, scenario=asdict(scenario), policy=policy, rows=records,
                  ens_mwh=sum(r["ens_mwh"] for r in records[w:]),
                  shortage_hours=sum(r["ens_mwh"] > 1e-6 for r in records[w:]))
    json.dumps(result, allow_nan=False)
    return result


def export(result, path):
    """Write strict JSON to a new file without overwriting existing evidence."""
    data = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


def _compare(actual, expected):
    if type(actual) is not type(expected):
        raise ValueError("type mismatch")
    if isinstance(expected, dict) and actual.keys() == expected.keys():
        for key in expected:
            _compare(actual[key], expected[key])
    elif isinstance(expected, list) and len(actual) == len(expected):
        for a, b in zip(actual, expected):
            _compare(a, b)
    elif isinstance(expected, float):
        if not abs(actual-expected) <= 1e-6:
            raise ValueError("numeric mismatch")
    elif actual != expected:
        raise ValueError("replay mismatch")


def audit(path):
    """Regenerate from the declared scenario and compare all exported fields."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj
    record = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    try:
        if record["schema"] != 1:
            raise ValueError("unknown schema")
        expected = replay(Scenario(**record["scenario"]), record["policy"])
    except (TypeError, KeyError) as exc:
        raise ValueError("invalid record") from exc
    _compare(record, expected)
    scored = [r["ens_mwh"] for r in record["rows"] if r["scored"]]
    if (any(r["ens_mwh"] < -1e-7 for r in record["rows"])
            or abs(sum(scored)-record["ens_mwh"]) > 1e-6
            or sum(v > 1e-6 for v in scored) != record["shortage_hours"]):
        raise ValueError("inconsistent energy or shortage count")
    return True
