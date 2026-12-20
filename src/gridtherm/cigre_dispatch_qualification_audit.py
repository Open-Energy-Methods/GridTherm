"""Independent root/fixed-point sample check and frozen baseline regression."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np
from .cigre_dispatch_qualification import topology,circuit,solve,VMIN,VMAX

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/v070a');args=p.parse_args();dest=Path(args.out)
    a=pd.read_csv(dest/'annual.csv');b=pd.read_csv('results/v069/annual.csv');old=b[(b['mode']=='shared_weather')&(b.policy=='storage_PQ')].set_index('rep');baseline=a[a.policy=='ranked_069'].set_index('rep');common=baseline.index.intersection(old.index);assert len(common)>0
    err=max(abs(baseline.loc[common,'ens']-old.loc[common,'eens']));assert err<1e-6
    e=pd.read_csv(dest/'episode.csv');rows=[]
    for file in ('stress_sample.csv','annual_sample.csv','episode_sample.csv'):
        for r in pd.read_csv(dest/file).itertuples(index=False):
            top=topology(r.code);c=circuit(top);s=np.array([complex(getattr(r,f'p{i}'),getattr(r,f'q{i}')) for i in range(1,15)]);v=solve(s,top);f=solve(s,top,'fixed');lim=c.limit.copy();lim[:4]=np.repeat([r.cap1,r.cap2],2);ids=c.ids;ve=max(abs(v['v']-f['v']));ke=max(abs(v['current']-f['current']));bad=not v['ok'] or not f['ok'] or np.any(v['vm'][ids]<VMIN-1e-7) or np.any(v['vm'][ids]>VMAX+1e-7) or np.any(v['current']>lim+1e-7) or max(ve,ke)>1e-7;rows.append(dict(source=file,rep=r.rep,mode=r.mode,policy=r.policy,hour=r.hour,code=r.code,voltage_error=ve,current_error=ke,balance=v['balance'],failed=bad))
    y=pd.DataFrame(rows);y.to_csv(dest/'sample_audit.csv',index=False);assert not y.failed.any();meta=dict(sample_cases=len(y),failed=int(y.failed.sum()),max_voltage_error=float(y.voltage_error.max()),max_current_error=float(y.current_error.max()),max_balance=float(y.balance.max()),v069_baseline_max_eens_error_mwh=float(err),annual_policy_years=len(a),annual_scored_hours=int(a.hours.sum()),episode_policy_runs=len(e),episode_scored_hours=int(e.hours.sum()),external=False);(dest/'audit.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
if __name__=='__main__':main()
