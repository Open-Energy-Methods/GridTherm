"""Re-solve all archived controller injections in pandapower's native CIGRE grid."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
import pandas as pd
import pandapower as pp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from gridtherm.cigre_external import native, TOL, PTOL
from gridtherm.cigre_mv import Topology, circuit, solve


def compare(point):
    top = Topology((False, True), (False, False, True), (1,)) if point["outage"] else Topology()
    s = np.array(point["p"]) + 1j*np.array(point["q"])
    local = solve(s, top)
    v, k, slack = native(pp, top, s)
    c = circuit(top)
    ids = np.r_[0, c.ids]
    off = np.setdiff1d(np.arange(15), ids)
    active = np.any(abs(c.C)>0, axis=1)
    if not local["ok"] or not np.isnan(v[off]).all() or not np.isfinite(v[ids]).all():
        raise ValueError("connectivity or convergence")
    if not np.isfinite(k[active]).all() or np.isinf(k).any() or np.any(abs(k[~active]) > TOL):
        raise ValueError("current mismatch")
    k[~active] = 0.
    dv = max(abs(v[ids]-local["v"][ids]))
    di = max(abs(k-local["current"]))
    ds = slack-local["slack"]
    return dict(voltage_pu=dv, current_pu=di, p_mw=abs(ds.real), q_mvar=abs(ds.imag),
                passed=max(dv, di)<TOL and max(abs(ds.real), abs(ds.imag))<PTOL)


if __name__ == "__main__":
    if not __debug__ or pp.__version__ != "3.3.0":
        raise RuntimeError("require assertions and pandapower 3.3.0")
    data = (HERE / "points.json").read_bytes()
    rows = []
    for point in json.loads(data):
        row = dict(case=point["case"], hour=point["hour"])
        try:
            row.update(compare(point))
        except Exception as exc:
            row.update(passed=False, error=str(exc))
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(HERE / "comparison.csv", index=False)
    print(hashlib.sha256(data).hexdigest(), len(rows), result.passed.sum())
    if len(rows) != 80 or not result.passed.all():
        raise SystemExit(1)
