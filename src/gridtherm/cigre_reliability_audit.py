"""Independent root-solver and thermal replay of one paired annual trajectory."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .cigre_reliability import *
from .cigre_study import thermal_step
from .network_dispatch import steady_rises

def audit_sample(path):
    df=pd.read_csv(path);rows=[]
    for r in df.itertuples(index=False):
        top=topology(r.code);c=circuit(top);s=np.array([complex(getattr(r,f'p{i}'),getattr(r,f'q{i}')) for i in range(1,15)]);v=solve(s,top);f=solve(s,top,'fixed');lim=c.limit.copy();lim[:4]=np.repeat([r.cap1,r.cap2],2);ids=c.ids
        err=max(abs(v['v']-f['v']));ke=max(abs(v['current']-f['current']));vmerr=max(abs(min(v['vm'][ids])-r.min_v),abs(max(v['vm'][ids])-r.max_v)) if len(ids) else 0.
        bad=not v['ok'] or not f['ok'] or np.any(v['vm'][ids]<VMIN-1e-7) or np.any(v['vm'][ids]>VMAX+1e-7) or np.any(v['current']>lim+1e-7) or max(err,ke,vmerr)>1e-7
        rows.append(dict(rep=r.rep,mode=r.mode,policy=r.policy,hour=r.hour,code=r.code,voltage_error=err,current_error=ke,saved_vm_error=vmerr,balance=v['balance'],failed=bad))
    return pd.DataFrame(rows)

def annual_replay(refine=False,rep=0):
    a,d,r,codes,_,_=trajectory(rep,'shared_weather');m=matrices(codes);out,s=simulate(a,d,r,*m,True,True,np.array([4,9]),0,0.,0,0.,refine)
    oo,gg=steady_rises(.55);state=np.tile([a[0]+1.08*oo,1.10*gg],(2,1));mx=np.zeros(6);soc=0.;rows=[]
    for h in range(len(a)):
        top=topology(int(codes[h]));c=circuit(top);v=solve(s[h],top);o=[];hp=[];lim=c.limit.copy();lim[:4]=np.repeat(out[h,13:15],2)
        for j,av in enumerate(top.transformers):state[j],x,y=thermal_step(state[j],max(v['current'][2*j:2*j+2]),a[h],av);o.append(x);hp.append(y)
        assert v['ok'] and np.all(v['current']<=lim+1e-7) and np.all(v['vm'][c.ids]>=VMIN-1e-7) and np.all(v['vm'][c.ids]<=VMAX+1e-7)
        assert max(o)<=OIL_MAX+1e-7 and max(hp)<=HOT_MAX+1e-7 and not out[h,9]
        soc+=ETA*out[h,6]-out[h,7]/ETA
        errs=[abs(max(o)-out[h,1]),abs(max(hp)-out[h,2]),abs(soc-out[h,8]),abs(s[h].real.sum()-(d[h].real.sum()-out[h,0]-out[h,5]+out[h,6]-out[h,7])),v['balance'],abs(max(v['current'][:4])-out[h,11])];mx=np.maximum(mx,errs)
        assert not(out[h,6]>1e-8 and out[h,7]>1e-8)
        if h>=WARM and (h-WARM)%97==0:
            rec=dict(rep=rep,mode='shared_weather',policy='storage_original_refined' if refine else 'storage_original',hour=h-WARM,code=int(codes[h]),ambient=a[h],cap1=out[h,13],cap2=out[h,14],min_v=min(v['vm'][c.ids],default=np.nan),max_v=max(v['vm'][c.ids],default=np.nan));rec.update({f'p{i+1}':s[h,i].real for i in range(14)});rec.update({f'q{i+1}':s[h,i].imag for i in range(14)});rows.append(rec)
    assert max(mx)<1e-6
    return dict(refine=refine,hours=len(a),scored_hours=len(a)-WARM,eens=out[WARM:,0].sum(),max_oil_error=mx[0],max_hot_error=mx[1],max_soc_error=mx[2],max_injection_error=mx[3],max_balance=mx[4],max_current_error=mx[5]),rows

def main():
    dest=Path('results/v068');sample=audit_sample(dest/'sample.csv');sample.to_csv(dest/'sample_audit.csv',index=False);assert not sample.failed.any()
    reports=[];ref=[]
    for f in (False,True):
        r,s=annual_replay(f);reports.append(r)
        if f:ref.extend(s)
        print(r,flush=True)
    # verify proportional annual experiment survived refactor numerically
    orig=pd.read_csv(dest/'annual.csv');expected=orig[(orig.rep==0)&(orig['mode']=='shared_weather')&(orig.policy=='storage_original')].eens.iloc[0];assert abs(expected-reports[0]['eens'])<1e-6
    cap=pd.read_csv(dest/'capacity_annual.csv');expected=cap[(cap.rep==0)&(cap.policy=='storage_original')&(cap.extra==0)&(cap.firm==0)].eens.iloc[0];assert abs(expected-reports[1]['eens'])<1e-6
    pd.DataFrame(ref).to_csv(dest/'refined_sample.csv',index=False)
    result=dict(sample_cases=len(sample),sample_failed=int(sample.failed.sum()),sample_maxima={k:float(sample[k].max()) for k in ['voltage_error','current_error','saved_vm_error','balance']},annual_replays=reports,external=False);(dest/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':main()
