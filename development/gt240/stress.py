"""Small deterministic fault-injection suite for the frozen adaptive controller."""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gridtherm import cigre_gt228 as m
from gridtherm.cigre_der import inputs, ETA
from gridtherm.cigre_mv import Topology, circuit, check
from gridtherm.thermal_gt226 import experiment_inputs

CASES = ("reference", "delayed", "blackout", "heat", "bias", "outages",
         "empty_peak", "export", "combined", "shorten", "unavailable")


def scenario(case):
    if case not in CASES:
        raise ValueError(case)
    # Include the rising solar ramp and afternoon peak. Both batteries start empty.
    d, g, tops, a = inputs("hot", "none", seed=240, hours=24)[:4]
    sl = slice(11, 19)
    d, g, tops, a = d[sl], g[sl], tops[sl], a[sl]
    sensor = experiment_inputs(240, "sampled", len(a), 0)
    sensor[-1][:] = 0
    if case == "delayed":
        sensor[-1][:] = np.minimum(np.arange(len(a)), 3)[:, None]
    if case in ("blackout", "combined"):
        sensor[-1][1:7] = -1
    if case in ("heat", "combined"):
        a += 10
    if case in ("outages", "combined"):
        tops[2:6] = [Topology((False, True), (False, False, True), (1,))]*4
    if case == "empty_peak":
        d[0] *= 2
    if case == "export":
        g *= 4
        d *= .35
        g[:, 0] += 22
    return d, g, tops, a, sensor


def simulate(case):
    d, g, tops, a, sensor = scenario(case)
    original, planner = m.causal_forecast, m.certified_plan

    def forecast(*args):
        df, gf, tf, af = original(*args)
        if case in ("bias", "combined"):
            df[1:] *= .8
            gf[1:] *= 1.3
        return df, gf, tf, af

    def plan(*args, **kwargs):
        if case == "unavailable" or (case == "shorten" and len(args[2]) > 1):
            raise RuntimeError("injected solver outage")
        return planner(*args, **kwargs)

    with patch.object(m, "causal_forecast", forecast), patch.object(m, "certified_plan", plan):
        try:
            rows = m.replay_mpc(d, g, tops, a, sensor, "adaptive", warm=0)
        except RuntimeError as error:
            if case == "unavailable" and str(error) == "injected solver outage":
                return dict(case=case, hours=0, status="rejected_solver_outage"), []
            raise
    if case == "unavailable" or len(rows) != len(a):
        raise ValueError("unexpected dispatch outcome")
    samples = []
    previous = np.zeros(2)
    for i, (row, top) in enumerate(zip(rows, tops)):
        s = np.array([complex(row[f"p{k}"],row[f"q{k}"]) for k in range(1,15)])
        c = circuit(top)
        limits = c.limit.copy()
        limits[:4] = np.repeat([row["k0"], row["k1"]], 2)
        r, bad = check(s, top, limits)
        soc, charge, discharge = [np.array([row[key+str(j)] for j in range(2)])
                                  for key in ("soc", "ch", "dis")]
        closure = soc-previous-ETA*charge+discharge/ETA
        disconnected = np.setdiff1d(np.arange(14), c.ids-1)
        if (bad or r["balance"] > 1e-6 or np.max(abs(closure)) > 1e-7
                or np.any(soc < -1e-7) or np.any(soc > 3+1e-7)
                or np.any(charge*discharge > 1e-7)
                or row["ens"]+1e-6 < d[i,disconnected].real.sum()
                or abs(s.real.sum()-row["demand"]+row["ens"]+row["renew_used"]
                       -row["charge"]+row["discharge"]) > 1e-6
                or max(row["hot"],row["ctrl_hot"]) > 109+1e-7
                or max(row["oil"],row["ctrl_oil"]) > 94+1e-7):
            raise ValueError((case, i, "constraint failure"))
        previous = soc
        samples.append(dict(case=case, hour=i, outage=not all(top.transformers),
                            reverse=bool(np.any(s.real < -1e-6)),
                            utilization=float(np.max(r["current"][4:]/limits[4:])),
                            p=s.real.tolist(), q=s.imag.tolist()))
    return dict(case=case, hours=len(rows), status="verified",
                tags=dict(Counter(r["status"] for r in rows)),
                ens_mwh=sum(r["ens"] for r in rows), peak_c=max(r["hot"] for r in rows),
                max_line_pu=max(s["utilization"] for s in samples)), samples


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable simulation assertions")
    records, points = [], []
    for case in CASES:
        result, samples = simulate(case)
        print(result, flush=True)
        records.append(result)
        points.extend(samples)
    for name, data in (("stress", records), ("points", points)):
        (HERE / (name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False, default=float)+"\n")
