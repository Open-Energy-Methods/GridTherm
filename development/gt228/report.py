"""Audit GT-228 trajectory records with frozen GT-227 root/plant verifier."""
from pathlib import Path
import runpy
import sys
import numpy as np
import pandas as pd
from gridtherm.cigre_der import BUS, ETA
from gridtherm.cigre_mv import circuit
from run import case_inputs, TRAIN, HOLDOUT

OUT = Path(__file__).parent
verify = runpy.run_path(str(OUT.parent / "gt227" / "report.py"))["verify"]


def independent_bus_check(f, k, e, seed):
    d, g, tops, *_ = case_inputs(k, e, seed)
    p = f[[f"p{i+1}" for i in range(14)]].to_numpy()
    q = f[[f"q{i+1}" for i in range(14)]].to_numpy()
    p[:, BUS] -= f[["ch0", "ch1"]].to_numpy() - f[["dis0", "dis1"]].to_numpy()
    q[:, BUS] += f[["qbat0", "qbat1"]].to_numpy()
    con = np.array([np.isin(np.arange(1,15), circuit(t).ids) for t in tops])
    # Each nonzero reactive demand identifies its served fraction. At buses
    # without reactive demand verify feasible active-only allocation intervals.
    known = abs(d.imag) > 1e-10
    frac = np.divide(q, d.imag, out=np.zeros_like(q), where=known)
    assert np.abs(q[~known]).max(initial=0) < 1e-7
    assert np.all(frac[known] >= -1e-7) and np.all(frac <= con + 1e-7)
    served = d.real * frac
    unknown = ~known
    lo = np.maximum(0, p)
    hi = np.minimum(d.real * con, p + g * con)
    assert np.all(lo[unknown] <= hi[unknown] + 1e-7)
    ren = served - p
    assert np.all(ren[known] >= -1e-7) and np.all(ren[known] <= (g*con)[known]+1e-7)
    target = d.real.sum(1) - f.ens.to_numpy()
    known_total = served.sum(1)
    assert np.all(target >= known_total + np.where(unknown,lo,0).sum(1)-1e-6)
    assert np.all(target <= known_total + np.where(unknown,hi,0).sum(1)+1e-6)
    np.testing.assert_allclose(target-p.sum(1), f.renew_used, atol=1e-6, rtol=0)


def report(name):
    df = pd.read_csv(OUT / (name+".csv.gz"), dtype={"event":str})
    groups = df.groupby(["kind","event","seed","mode"])
    expected = ({"refined","adaptive_low","reserve_only","adaptive"} if name=="training"
                else {"refined","adaptive","ranked"} if name=="episodes" else {"adaptive","refined","ranked"})
    cases = TRAIN if name=="training" else HOLDOUT if name=="episodes" else sorted({(k,e,s) for k,e,s,m in groups.groups})
    assert set(groups.groups)=={(k,e,s,m) for k,e,s in cases for m in expected}
    rows=[]
    for (k,e,s,m), f in groups:
        r=verify(f,k,e,s,m)
        if m!="ranked":
            independent_bus_check(f,k,e,s)
            r["charge_outside_legacy_gate"] = f.loc[~f.gate_legacy.astype(bool),"charge"].sum()
            r["discharge_inside_legacy_gate"] = f.loc[f.gate_legacy.astype(bool),"discharge"].sum()
            r["repair_hours"] = f.status.str.contains("_repair").sum()
        r["charge_all"]=f.charge.sum()
        r["discharge_all"]=f.discharge.sum()
        # Whole-trajectory ENS with start SOC=0; credit terminal stored
        # energy only as a sensitivity at one MWh delivered/MWh ENS.
        r["ens_terminal_credit"]=r["all_ens"]-ETA*r["end_soc"]
        rows.append(r)
    result=pd.DataFrame(rows)
    result.to_csv(OUT / (name+"_summary.csv"),index=False)
    print(name,len(result),"runs",len(df),"verified hours")
    print(result.groupby("mode")[["ens","all_ens","end_soc","ens_terminal_credit","charge_all","discharge_all","over_margin","seconds"]].sum().round(4).to_string())
    print("hot max",result.groupby("mode").hot.max().to_dict())
    return result

if __name__=="__main__":
    for name in sys.argv[1:] or ["training","episodes"]:
        report(name)
