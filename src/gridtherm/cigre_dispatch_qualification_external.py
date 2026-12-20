"""Native pandapower replay of frozen annual-dispatch samples, not all annual hours."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .cigre_reliability import topology
from .cigre_mv import circuit,solve,VMIN,VMAX
from .cigre_external import native,TOL,PTOL

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='external_benchmarks/cigre_v070a');a=p.parse_args();dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    import pandapower as pp
    if pp.__version__!='3.3.0':raise RuntimeError('Require pandapower 3.3.0')
    files=[Path('results/v070a')/name for name in ('stress_sample.csv','annual_sample.csv','episode_sample.csv')];df=pd.concat([pd.read_csv(x) for x in files],ignore_index=True);rows=[]
    for r in df.itertuples(index=False):
        top=topology(r.code);c=circuit(top);s=np.array([complex(getattr(r,f'p{i}'),getattr(r,f'q{i}')) for i in range(1,15)]);rec=dict(rep=r.rep,mode=r.mode,policy=r.policy,hour=r.hour,code=r.code,status='FAIL',error='')
        try:
            local=solve(s,top);v,k,slack=native(pp,top,s);ids=np.r_[0,c.ids];off=np.setdiff1d(np.arange(15),ids);active=np.any(abs(c.C)>0,axis=1)
            if not local['ok'] or not np.all(np.isfinite(v[ids])) or not np.all(np.isnan(v[off])):raise RuntimeError('connectivity or convergence mismatch')
            if not np.all(np.isfinite(k[active])) or np.any(np.isinf(k[~active])) or np.any(abs(k[~active][np.isfinite(k[~active])])>TOL):raise RuntimeError('terminal status mismatch')
            k[~active]=0.;lim=c.limit.copy();lim[:4]=np.repeat([r.cap1,r.cap2],2)
            rec.update(voltage_error_pu=float(max(abs(v[ids]-local['v'][ids]))),current_error_pu=float(max(abs(k-local['current']))),slack_p_error_mw=float(abs(slack.real-local['slack'].real)),slack_q_error_mvar=float(abs(slack.imag-local['slack'].imag)),electrical_violation=bool(np.any(abs(v[c.ids])<VMIN-1e-6) or np.any(abs(v[c.ids])>VMAX+1e-6) or np.any(k>lim+1e-6)))
            if max(rec['voltage_error_pu'],rec['current_error_pu'])<TOL and max(rec['slack_p_error_mw'],rec['slack_q_error_mvar'])<PTOL and not rec['electrical_violation']:rec['status']='PASS'
            else:rec['error']='comparison or limit failed'
        except Exception as exc:rec['error']=repr(exc)
        rows.append(rec)
        if len(rows)%100==0:print('Completed',len(rows),'failures',sum(x['status']!='PASS' for x in rows),flush=True)
    x=pd.DataFrame(rows);path=dest/'comparison.csv';x.to_csv(path,index=False);keys=['voltage_error_pu','current_error_pu','slack_p_error_mw','slack_q_error_mvar'];meta=dict(cases=len(x),passed=int((x.status=='PASS').sum()),failed=int((x.status!='PASS').sum()),pandapower=pp.__version__,python=sys.version,source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),maximum_errors={k:float(x[k].max()) if k in x and x[k].notna().any() else None for k in keys});(dest/'summary.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2));sys.exit(int(meta['failed']>0))
if __name__=='__main__':main()
