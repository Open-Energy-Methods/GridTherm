"""Descriptive annual ranked panel and structural disconnected-demand lower bound."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit import case_inputs, circuit, OUT
from ranked_panel import SEEDS

rows=[]
for seed in SEEDS:
    path=(OUT.parent/"gt228"/"annual_ranked_45900.csv.gz" if seed==45900
          else OUT/f"annual_full_{seed}_ranked.csv.gz")
    f=pd.read_csv(path)
    d,g,t,a,c,warm=case_inputs("annual","full",seed)
    assert np.array_equal(f.h,np.arange(len(a))) and np.array_equal(f.score,np.arange(len(a))>=warm)
    con=np.array([np.isin(np.arange(1,15),circuit(top).ids) for top in t])
    disconnected=((~con)*d.real).sum(1)
    assert np.min(f.ens-disconnected)>-1e-6
    f=f.iloc[warm:].copy()
    f["disconnected"]=disconnected[warm:]
    f["connected"]=f.ens-f.disconnected
    av=np.array([top.transformers for top in t[warm:]])
    line=np.array([bool(top.failed_lines) for top in t[warm:]])
    failed=(~av).any(1)
    f["topology"]=np.select([failed&line,failed,line],["transformer_and_line","transformer","line"],default="normal")
    for group,g in f.groupby("topology"):
        rows.append(dict(seed=seed,topology=group,hours=len(g),ens=g.ens.sum(),
                         disconnected_ENS=g.disconnected.sum(),connected_ENS=g.connected.sum(),
                         shortage_hours=(g.ens>1e-6).sum(),max_hot=g.hot.max()))
out=pd.DataFrame(rows)
out.to_csv(OUT/"ranked_panel_attribution.csv",index=False)
tot=out.groupby("seed").agg(ENS=("ens","sum"),disconnected_ENS=("disconnected_ENS","sum"),
                           connected_ENS=("connected_ENS","sum"),shortage_hours=("shortage_hours","sum"))
tot["connected_share"]=tot.connected_ENS/tot.ENS
tot.to_csv(OUT/"ranked_panel_structural_bound.csv")
print(tot.to_string())
