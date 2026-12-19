"""Independent fixed-point and dense thermal replay of the saved dispatch.
Dense minute sampling is a diagnostic; the quarter-step enclosure is the bound.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .cigre_mv import circuit,solve,VMIN,VMAX
from .cigre_opf_study import inputs
from .network_dispatch import BASE,steady_rises,HOT_MAX,OIL_MAX

def verify(path=Path('results/v066/hourly.csv')):
    rows=[];df=pd.read_csv(path);exp=np.exp(-np.arange(61)[:,None]*BASE.rates()[:2])
    for (weather,event,policy),group in df.groupby(['weather','event','policy'],sort=True):
        d,tops,a,state=inputs(weather,event);group=group.sort_values('hour');assert np.array_equal(group.hour,np.arange(48))
        for x in group.itertuples(index=False):
            t=int(x.hour);top=tops[t];c=circuit(top);f=np.array([getattr(x,f'fraction_{i}') for i in range(1,15)]);s=d[t]*f;r=solve(s,top,'fixed');ref=solve(s,top);oil=[];hot=[]
            for i,av in enumerate(top.transformers):
                k=max(r['current'][2*i:2*i+2]);o,g=steady_rises(k);eq=np.array([a[t]+1.08*o,1.10*g]) if av else np.array([a[t],0.]);tr=eq+(state[i]-eq)*exp;state[i]=tr[-1];oil.append(tr[:,0].max());hot.append(tr.sum(1).max())
            lim=c.limit.copy();lim[:4]=np.repeat([x.cap1,x.cap2],2);bad=not r['ok'] or np.any(r['vm'][c.ids]<VMIN-1e-7) or np.any(r['vm'][c.ids]>VMAX+1e-7) or np.any(r['current']>lim+1e-7) or max(oil)>OIL_MAX+1e-7 or max(hot)>HOT_MAX+1e-7 or max(oil)>x.peak_oil+1e-7 or max(hot)>x.peak_hot+1e-7
            rows.append(dict(weather=weather,event=event,policy=policy,hour=t,voltage_error=float(max(abs(r['v']-ref['v']))),current_error=float(max(abs(r['current']-ref['current']))),balance=r['balance'],dense_peak_oil=max(oil),dense_peak_hot=max(hot),oil_enclosure_margin=x.peak_oil-max(oil),hot_enclosure_margin=x.peak_hot-max(hot),failed=bad))
    return pd.DataFrame(rows)

def main():
    out=Path('results/v066');src=out/'hourly.csv';a=verify(src);a.to_csv(out/'independent_replay.csv',index=False);meta=dict(cases=len(a),failed=int(a.failed.sum()),max_voltage_error=float(a.voltage_error.max()),max_current_error=float(a.current_error.max()),max_balance=float(a.balance.max()),min_oil_margin=float(a.oil_enclosure_margin.min()),min_hot_margin=float(a.hot_enclosure_margin.min()),max_dense_hot=float(a.dense_peak_hot.max()),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest());(out/'independent_replay.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta);assert not a.failed.any()
if __name__=='__main__':main()
