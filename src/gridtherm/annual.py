"""Annual conditional thermal simulation using raw current as an empirical proxy.
No conversion to MVA or loss watts; observed ambient and current, not forecasts.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.optimize import least_squares
from .data import load,metrics
from .reduction import design

TARGETS=['top_oil_c','bottom_oil_c','hv_mid_c','lv_mid_c']
def partitions(index):
    start=np.r_[True,np.diff(index.asi8)!=3600*10**9]
    for date in ['2024-07-01','2024-10-01']:
        k=np.searchsorted(index,pd.Timestamp(date))
        if k<len(index):start[k]=True
    starts=np.flatnonzero(start);return list(zip(starts,np.r_[starts[1:],len(index)]))

def simulate(index,ambient,current,y,p):
    """x_dot=(ambient+offset+gain*(I/40A)^2-x)/tau. ZOH, measured initialization at segment start."""
    tau,offset,gain=p; a=np.exp(-1/tau);eq=ambient+offset+gain*(current/40)**2
    out=np.empty(len(y));valid=np.ones(len(y),bool)
    for i,j in partitions(index):
        out[i]=y[i];valid[i]=False
        if j>i+1:out[i+1:j],_=lfilter([1-a],[1,-a],eq[i:j-1],zi=[a*y[i]])
    return out,valid

def main():
    a,c,_=load('data/raw');ix=a.index;train=ix<pd.Timestamp('2024-07-01');val=(ix>=pd.Timestamp('2024-07-01'))&(ix<pd.Timestamp('2024-10-01'));test=ix>=pd.Timestamp('2024-10-01');ambient=a.ambient_c.to_numpy();current=a.current_a.to_numpy();out=Path('results/v030'); rows=[]; pars={};predicted=a.copy();table=pd.DataFrame(index=ix)
    for target in TARGETS:
        y=a[target].to_numpy(); ixtr=ix[train];yt=y[train];at=ambient[train];it=current[train];
        def residual(p):
            v,m=simulate(ixtr,at,it,yt,p);return (v-yt)[m]
        r=least_squares(residual,[12,5,3],bounds=([.1,0,0],[720,80,200]),ftol=1e-10,xtol=1e-10);p=r.x; pred,valid=simulate(ix,ambient,current,y,p);predicted[target]=pred; table['measured_'+target]=y;table['simulated_'+target]=pred;pars[target]=dict(tau_h=p[0],offset_K=p[1],gain_K=p[2],success=bool(r.success));
        X=np.c_[np.ones(len(y)),(current/40)**2];coef=np.linalg.lstsq(X[train],(y-ambient)[train],rcond=None)[0];static=ambient+X@coef;persist=np.empty(len(y))
        for i,j in partitions(ix):persist[i:j]=y[i]
        for split,s in [('train',train),('validation',val),('evaluation',test)]:
            m=s&valid
            for name,yp in [('dynamic',pred),('static',static),('segment_persistence',persist)]:rows.append(dict(target=target,model=name,split=split,**metrics(yp[m],y[m])))
    pd.DataFrame(rows).to_csv(out/'annual_thermal_metrics.csv',index=False);table.to_csv(out/'annual_thermal_predictions.csv');(out/'annual_thermal_parameters.json').write_text(json.dumps(pars,indent=2));
    # Propagate thermal predictions through the force mapping selected in reduction.py; no refit.
    diag=json.loads((out/'diagnostics.json').read_text())['force'];name=diag['selected'];kind,tau=(name.rsplit('_',1)[0],int(name.rsplit('_',1)[1])) if name.startswith(('lag','piecewise')) else (name,24);p=np.asarray(diag['parameters'][name]['coefficients']);yp=design(predicted,kind,tau)@p;y=a.clamp_kn.to_numpy();ym=design(a,kind,tau)@p;f=[]
    for split,s in [('train',train),('validation',val),('evaluation',test)]:
        # Exclude reset hour from both mappings; retain subsequent hours as conditional simulations.
        for model,v in [('measured_temperature_mapping',ym),('simulated_temperature_mapping',yp)]:f.append(dict(model=model,split=split,**metrics(v[s&valid],y[s&valid])))
    pd.DataFrame(f).to_csv(out/'force_cascade_metrics.csv',index=False);pd.DataFrame({'measured_kn':y,'measured_temperature_mapping':ym,'simulated_temperature_mapping':yp},index=ix).to_csv(out/'force_cascade_predictions.csv');print(pd.DataFrame(rows).query("split=='evaluation'").to_string(index=False));print(pd.DataFrame(f).to_string(index=False));print(pars)
if __name__=='__main__':main()
