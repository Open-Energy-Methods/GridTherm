"""Post-hoc one-decision counterfactual; no controller tuning or trajectory reset.

Take the first scored healthy-topology adaptive shortage in the saved prefix.
Hold its actual prior battery/thermal/observer history fixed, vary only the
dispatch objective/gate for this decision; the resulting actions are not used
in chronological qualification.
"""
import argparse
import numpy as np
import pandas as pd
from audit import case_inputs,SEED,OUT,experiment_inputs,read_mode
from gridtherm.cigre_gt227 import upper_initial,update_upper,causal_forecast,Rating
from gridtherm.cigre_gt228 import decide
from gridtherm.network_dispatch import steady_rises


def run(seed=SEED,source="cache",target="healthy"):
    inputs=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inputs
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    f=read_mode("adaptive",seed,inputs,sensor,source)
    f=f[(f.score)&(f.ens>1e-6)]
    if target=="healthy":
        hours=[int(h) for h in f.h if all(t[int(h)].transformers) and not t[int(h)].failed_lines]
    else:
        hours=[int(h) for h in f.h if not all(t[int(h)].transformers) and f.loc[f.h==h,"charge"].iloc[0]>1e-6]
    if not hours:
        print("No matching adaptive shortage available")
        return
    h=hours[0]
    f=read_mode("adaptive",seed,inputs,sensor,source)
    params,offset,bias,noise,lat=sensor
    truth=np.empty((h+1,2,2))
    truth[0,:,0]=a[0]+params[:,0]*steady_rises(.55)[0]+offset[:,0]
    truth[0,:,1]=params[:,1]*steady_rises(.55)[1]+offset[:,1]
    for j in range(2):
        truth[1:,j]=f.loc[:h-1,[f"true_oil{j}",f"true_grad{j}"]]
    state=np.array([[f.loc[h-1,f"upper_oil{j}"],f.loc[h-1,f"upper_grad{j}"]] for j in range(2)])
    soc=f.loc[h-1,["soc0","soc1"]].to_numpy(dtype=float)
    history=[(a[i],t[i].transformers,f.loc[i,["curr0","curr1"]].to_numpy(dtype=float)) for i in range(h)]
    stamps=np.where(lat[h]>=0,h-lat[h],-1)
    last=np.max(np.where(lat[:h]>=0,np.arange(h)[:,None]-lat[:h],-1),axis=0)
    meas=np.zeros((2,2))
    for j,s in enumerate(stamps):
        if s>=0:meas[j]=truth[s,j]+bias[j]+noise[s,j]
    state,last=update_upper(state,history,meas,stamps,last,h)
    forecast=causal_forecast(d,g,t,a,h,min(3,len(a)-h))
    rows=[]
    for mode,reserve,adaptive in [("refined",.05,False),("reserve_only",.75,False),
                                  ("adaptive_low",.05,True),("adaptive",.75,True)]:
        p,cert,status=decide(*forecast,state,soc,h,Rating(reserve=reserve),adaptive=adaptive)
        ens=float(d[h].real@(1-p["f"][0]))
        if mode=="adaptive":
            np.testing.assert_allclose(ens,f.loc[h,"ens"],rtol=0,atol=1e-7)
        rows.append(dict(seed=seed,h=h,scored_hour=h-warm,mode=mode,reserve=reserve,
                         initial_soc=soc.sum(),immediate_ENS=ens,
                         forecast_ENS=float(np.sum(forecast[0][:len(p["f"])].real*(1-p["f"]))),
                         charge=p["ch"][0].sum(),discharge=p["dis"][0].sum(),
                         final_forecast_soc=p["soc"][-1].sum(),hot_bound=cert[0][2],status=status))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/("local_diagnostic.csv" if target=="healthy" else "local_outage_charge_diagnostic.csv"),index=False)
    print(result.to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["cache","saved"],default="cache")
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--target",choices=["healthy","outage_charge"],default="healthy")
    a=p.parse_args()
    run(a.seed,a.source,a.target)
