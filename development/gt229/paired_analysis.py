"""Descriptive paired shortage and event comparisons for an audited prefix.

This does not assume independent hours or outage episodes, and produces no
confidence interval or annual extrapolation.
"""
import numpy as np
import pandas as pd
from pathlib import Path
OUT=Path(__file__).resolve().parent

def analyze():
    h=pd.read_csv(OUT/"paired_hourly.csv.gz")
    ep=pd.read_csv(OUT/"episode.csv")
    assert set(["adaptive","refined","ranked"]).issubset(h)
    rows=[]
    for mode in ("refined","adaptive"):
        for tol in (1e-6,.01,.1,1.):
            a=h[mode].to_numpy();b=h.ranked.to_numpy()
            ma=a>tol;mb=b>tol
            row=dict(mode=mode,threshold_MWh=tol,compared_hours=len(h),
                both_shortage=int((ma&mb).sum()),
                mpc_only_shortage=int((ma&~mb).sum()),
                ranked_only_shortage=int((~ma&mb).sum()),
                neither_shortage=int((~ma&~mb).sum()),
                mpc_only_energy=float(a[ma&~mb].sum()),
                ranked_only_energy=float(b[~ma&mb].sum()),
                common_mpc_energy=float(a[ma&mb].sum()),
                common_ranked_energy=float(b[ma&mb].sum()),
                overall_ENS_delta=float((a-b).sum()),
                energy_improved_hours=int((a<b-1e-6).sum()),
                energy_worsened_hours=int((a>b+1e-6).sum()))
            assert sum(row[k] for k in ("both_shortage","mpc_only_shortage","ranked_only_shortage","neither_shortage"))==len(h)
            rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"paired_shortage_thresholds.csv",index=False)
    wide=ep.pivot(index="episode",columns="mode",values="ENS")
    for mode in ("refined","adaptive"):
        wide[mode+"_minus_ranked"]=wide[mode]-wide.ranked
    wide["adaptive_minus_refined"]=wide.adaptive-wide.refined
    wide["hours"]=ep[ep["mode"]=="ranked"].set_index("episode").hours
    for mode in ("refined","adaptive","ranked"):
        np.testing.assert_allclose(wide[mode].sum(),h[mode].sum(),atol=1e-7,rtol=0)
    wide.to_csv(OUT/"paired_episode.csv")
    print(summary.to_string(index=False))
    return summary

if __name__=="__main__":
    analyze()
