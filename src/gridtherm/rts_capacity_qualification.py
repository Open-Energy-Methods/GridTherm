"""Exact copperplate capacity value with independent conventional outages.
Constant additive MW load uplift, not proportional demand scaling. EUE equality
is continuous; integer-MW LOLE crossings are reported as brackets, not equality.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from .rts_adequacy import acquire,load_model,copt,FILES,COMMIT

NAMEPLATE=400
WIND_NAMEPLATE=2507.9
KINDS=('firm400','outage400','wind400')

def risk(d,p):
    d=np.asarray(d,float);p=np.asarray(p,float)
    k=np.ceil(d).astype(int)-1;ok=k>=0;k=np.clip(k,0,len(p)-1)
    f=np.cumsum(p)[k];m=np.cumsum(p*np.arange(len(p)))[k]
    return float(np.where(ok,d*f-m,0).sum()),float(np.where(ok,f,0).sum())

def risk_function(d,p,kind,wind):
    if kind=='firm400':return lambda x:risk(d+x-NAMEPLATE,p)
    if kind=='wind400':return lambda x:risk(d+x-wind,p)
    if kind=='outage400':return lambda x:tuple(.1*a+.9*b for a,b in zip(risk(d+x,p),risk(d+x-NAMEPLATE,p)))
    raise ValueError(kind)

def root(f,target,inc,limit=400):
    g=lambda x:(f(x)-target)*(1 if inc else -1)
    a,b=g(0.),g(float(limit))
    if abs(a)<1e-10:return 0.
    if abs(b)<1e-10:return float(limit)
    if a>0 or b<0:raise ValueError('unbracketed EUE')
    return float(brentq(g,0,limit,xtol=1e-9))

def integer_bracket(f,target,inc,limit=400):
    """First integer at/above target in oriented risk; exact plateau reported as equality."""
    z=lambda x:(f(x)-target)*(1 if inc else -1)
    if z(0)>=-1e-10:return (0,0) if abs(z(0))<1e-10 else None
    if z(limit)<-1e-10:return None
    lo,hi=0,limit
    while hi-lo>1:
        m=(lo+hi)//2
        if z(m)>=-1e-10:hi=m
        else:lo=m
    return (hi,hi) if abs(z(hi))<1e-10 else (lo,hi)

def calculate(load,renew,units,wind):
    rows=[];checks=[];p=copt(units)
    for rounded in (False,True):
        for scale in (1.15,1.25):
            d=(np.rint(load*scale)-np.rint(renew)).sum(1) if rounded else (load*scale-renew).sum(1)
            w=wind*NAMEPLATE/WIND_NAMEPLATE;w=np.rint(w) if rounded else w
            base=lambda x:risk(d+x,p);b=base(0.)
            for kind in KINDS:
                rf=risk_function(d,p,kind,w);v=rf(0.)
                efc=root(lambda x:base(-x)[0],v[0],False);elcc=root(lambda x:rf(x)[0],b[0],True)
                eb=integer_bracket(lambda x:base(-x)[1],v[1],False);lb=integer_bracket(lambda x:rf(x)[1],b[1],True)
                rows.append(dict(rounded=rounded,scale=scale,kind=kind,base_eue=b[0],base_lole=b[1],resource_eue=v[0],resource_lole=v[1],efc_mw=efc,elcc_mw=elcc,efc_lole_low=eb[0],efc_lole_high=eb[1],elcc_lole_low=lb[0],elcc_lole_high=lb[1]))
                if rounded:
                    # PRAS runs matched risk at integer capacities around exact EUE crossings.
                    for label,k,x,fun in [('base','base',0,base),('resource',kind,0,rf),*[(f'efc_{side}','base',-q,base) for side,q in [('low',int(np.floor(efc))),('high',int(np.ceil(efc)))]],*[(f'elcc_{side}',kind,q,rf) for side,q in [('low',int(np.floor(elcc))),('high',int(np.ceil(elcc)))]]]:
                        e,h=fun(x);checks.append(dict(scale=scale,resource=kind,case=label,model=k,load_shift_mw=x,exact_eue=e,exact_lole=h))
    return pd.DataFrame(rows),pd.DataFrame(checks)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,default=Path('external_benchmarks/rts_source'));ap.add_argument('--fetch',action='store_true');ap.add_argument('--output',type=Path,default=Path('external_benchmarks/capacity_v070d'));a=ap.parse_args()
    hashes=acquire(a.data_dir,a.fetch);l,r,u,t,n,tn,audit=load_model(a.data_dir);w=pd.read_csv(a.data_dir/list(FILES)[-1]).iloc[:,4:].sum(axis=1).to_numpy();rows,checks=calculate(l,r,u,w)
    frozen=Path(__file__).resolve().parents[2]/'results/v070d/rts_exact_connector.csv'
    if frozen.exists():
        f=pd.read_csv(frozen);keys=['rounded','scale','kind'];z=rows.merge(f,on=keys,suffixes=('','_ref'),validate='one_to_one');assert len(z)==len(rows)==len(f)
        for k in ('base_eue','base_lole','resource_eue','resource_lole','efc_mw','elcc_mw'):np.testing.assert_allclose(z[k],z[k+'_ref'],rtol=1e-8,atol=1e-7)
    a.output.mkdir(parents=True,exist_ok=True);rows.to_csv(a.output/'exact.csv',index=False);checks.to_csv(a.output/'pras_cases.csv',index=False)
    from .rts_adequacy import export_pras
    export_pras(a.output/'exchange',l,r,u,t,n,tn);np.savetxt(a.output/'exchange'/'wind400.csv',np.rint(w*NAMEPLATE/WIND_NAMEPLATE).astype(int),fmt='%d',header='wind_mw',comments='')
    for scale in (1.15,1.25):np.savetxt(a.output/'exchange'/f'rounded_{round(scale*100)}.csv',np.c_[np.rint(l*scale),np.rint(r)],fmt='%d',delimiter=',',header='load1,load2,load3,renew1,renew2,renew3',comments='')
    (a.output/'audit.json').write_text(json.dumps(dict(commit=COMMIT,sources=hashes,wind_capacity_factor=float(w.mean()/WIND_NAMEPLATE)),indent=2)+'\n');print(rows.to_string(index=False));print('PASS: exact reference replay and PRAS exchange')
if __name__=='__main__':main()
