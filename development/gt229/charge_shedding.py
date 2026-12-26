"""Co-occurrence of charging and load shedding in certified MPC dispatch.

This is descriptive, not proof that energy can be transferred to a different
bus or that the charging action caused the lost load.
"""
import argparse
import numpy as np
import pandas as pd
from audit import case_inputs,SEED,OUT,experiment_inputs,read_mode
from gridtherm.cigre_der import BUS

def run(seed=SEED,source="saved"):
    inputs=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inputs
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    frames={m:read_mode(m,seed,inputs,sensor,source) for m in ("adaptive","refined")}
    n=min(map(len,frames.values()))
    rows=[]
    for mode,f in frames.items():
        f=f.iloc[:n]
        for j,b in enumerate(BUS):
            q=f[f"q{b+1}"]+f[f"qbat{j}"]
            reactive=d[:n,b].imag
            frac=np.divide(q,reactive,out=np.zeros(n),where=abs(reactive)>1e-10)
            local_shed=d[:n,b].real*(1-frac)
            for h in np.flatnonzero((f.score)&(f.ens>1e-6)&(f[f"ch{j}"]>1e-6)):
                assert abs(reactive[h])>1e-10, "battery bus reactive demand required"
                rows.append(dict(mode=mode,h=int(h),score_hour=int(h)-warm,bus=int(b)+1,
                                 transformer_outage=not all(t[h].transformers),
                                 system_ENS=float(f.ens.iloc[h]),local_shed=max(0.,float(local_shed[h])),
                                 charge=float(f[f"ch{j}"].iloc[h]),soc=float(f[f"soc{j}"].iloc[h])))
    out=pd.DataFrame(rows,columns=["mode","h","score_hour","bus","transformer_outage",
                                    "system_ENS","local_shed","charge","soc"])
    out.to_csv(OUT/"charge_shedding.csv",index=False)
    if len(out):
        print(out.groupby("mode").agg(bus_hours=("h","size"),hours=("h","nunique"),
              charge=("charge","sum"),local_shed=("local_shed","sum")).to_string())
        print("local shed with charge",out[out.local_shed>1e-6].to_string(index=False))
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["saved","cache"],default="saved")
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    run(a.seed,a.source)
