"""Native pandapower cross-check of signed net injections and chronological thermal replay.
Uses native CIGRE network; resources are replayed as equivalent signed PQ injections.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .cigre_der import PV,WIND,inputs,thermal_step,HOT_MAX,OIL_MAX
from .cigre_mv import circuit,solve,VMIN,VMAX
from .cigre_external import native,TOL,PTOL

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='external_benchmarks/cigre_v067');p.add_argument('--input',default='results/v067/hourly.csv');args=p.parse_args()
    import pandapower as pp
    from pandapower.networks import create_cigre_network_mv
    if pp.__version__!='3.3.0':raise RuntimeError('Require pandapower 3.3.0')
    n=create_cigre_network_mv(with_der='pv_wind');rated=np.zeros(14)
    for r in n.sgen.itertuples():rated[int(r.bus)-1]+=r.p_mw
    if not np.allclose(rated,PV+WIND,rtol=0,atol=1e-10):raise RuntimeError('native DER nameplate mismatch')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);path=Path(args.input);src=pd.read_csv(path);rows=[]
    for (weather,event,policy),group in src.groupby(['weather','event','policy'],sort=True):
        d,g,tops,a,state=inputs(weather,event);group=group.sort_values('hour');assert np.array_equal(group.hour,np.arange(48));valid=True
        for x in group.itertuples(index=False):
            t=int(x.hour);top=tops[t];c=circuit(top);s=np.array([complex(getattr(x,f'p{j}'),getattr(x,f'q{j}')) for j in range(1,15)]);rec=dict(weather=weather,event=event,policy=policy,hour=t,status='FAIL',error='')
            try:
                if not valid:raise RuntimeError('earlier external replay failed')
                local=solve(s,top);v,k,slack=native(pp,top,s);ids=np.r_[0,c.ids];off=np.setdiff1d(np.arange(15),ids);active=np.any(abs(c.C)>0,axis=1)
                if not local['ok'] or not np.all(np.isfinite(v[ids])) or not np.all(np.isnan(v[off])):raise RuntimeError('connectivity or convergence mismatch')
                if not np.all(np.isfinite(k[active])) or np.any(np.isinf(k[~active])) or np.any(abs(k[~active][np.isfinite(k[~active])])>TOL):raise RuntimeError('terminal status mismatch')
                k[~active]=0.;o=[];h=[]
                for i,av in enumerate(top.transformers):state[i],oo,hh=thermal_step(state[i],max(k[2*i:2*i+2]),a[t],av);o.append(oo);h.append(hh)
                lim=c.limit.copy();lim[:4]=np.repeat([x.cap1,x.cap2],2)
                rec.update(voltage_error_pu=float(max(abs(v[ids]-local['v'][ids]))),current_error_pu=float(max(abs(k-local['current']))),slack_p_error_mw=float(abs(slack.real-local['slack'].real)),slack_q_error_mvar=float(abs(slack.imag-local['slack'].imag)),oil_error=float(abs(max(o)-x.peak_oil)),hot_error=float(abs(max(h)-x.peak_hot)),electrical_violation=bool(np.any(abs(v[c.ids])<VMIN-1e-6) or np.any(abs(v[c.ids])>VMAX+1e-6) or np.any(k>lim+1e-6)),thermal_violation=bool(max(o)>OIL_MAX+1e-5 or max(h)>HOT_MAX+1e-5))
                if max(rec['voltage_error_pu'],rec['current_error_pu'])<TOL and max(rec['slack_p_error_mw'],rec['slack_q_error_mvar'])<PTOL and max(rec['oil_error'],rec['hot_error'])<1e-5 and not rec['electrical_violation'] and not rec['thermal_violation']:rec['status']='PASS'
                else:rec['error']='tolerance or operating constraint exceeded'
            except Exception as exc:rec['error']=repr(exc);valid=False
            rows.append(rec)
            if len(rows)%100==0:print(f'Completed {len(rows)}, failed {sum(r["status"]!="PASS" for r in rows)}',flush=True)
    df=pd.DataFrame(rows);csv=out/'comparison.csv';df.to_csv(csv,index=False);keys=['voltage_error_pu','current_error_pu','slack_p_error_mw','slack_q_error_mvar','oil_error','hot_error'];summary=dict(cases=len(df),passed=int((df.status=='PASS').sum()),failed=int((df.status!='PASS').sum()),pandapower=pp.__version__,python=sys.version,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),native_der_nameplates_verified=True,maximum_errors={k:float(df[k].max()) if k in df and df[k].notna().any() else None for k in keys});(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));sys.exit(int(summary['failed']>0))
if __name__=='__main__':main()
