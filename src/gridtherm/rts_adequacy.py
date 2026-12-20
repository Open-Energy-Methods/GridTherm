"""RTS-GMLC reduced adequacy benchmark, not a full bus-level RTS or PRAS model.
Fetch pinned original CSV bytes on an internet-enabled machine. No data downloads
on import. Day-ahead profiles are deterministic availability proxies, not actuals.
"""
from pathlib import Path
import argparse, hashlib, json, urllib.request
import numpy as np
import pandas as pd
from scipy.optimize import linprog

COMMIT = '3ece0d3725c844056132393ee252b3083dd4eab4'
ROOT = f'https://raw.githubusercontent.com/GridMod/RTS-GMLC/{COMMIT}/RTS_Data/'
FILES = {
 'SourceData/bus.csv':'0295a8c5d6634874d9253b2222d9fb995e65bcba',
 'SourceData/gen.csv':'f7811443081656378ff00a15578129d73e83f048',
 'SourceData/branch.csv':'ab9e5a6b7f38ed74e0b8f035333b6a6776f05163',
 'SourceData/dc_branch.csv':'8b41a6cc961b2e695f141c4f9b318aae66534e85',
 'SourceData/storage.csv':'f1cb781187d80dcb7f9e6435ad1c038c5c60b2b5',
 'timeseries_data_files/Load/DAY_AHEAD_regional_Load.csv':'6f0ef99beb7fd06fd9aecbfd8eb73d2e9393742e',
 'timeseries_data_files/Hydro/DAY_AHEAD_hydro.csv':'4cf7409e7733faba4ac705c88e2273b8e7af02c3',
 'timeseries_data_files/PV/DAY_AHEAD_pv.csv':'ee97be0fd5f28c4a550db46d70b46f9d9e52a934',
 'timeseries_data_files/RTPV/DAY_AHEAD_rtpv.csv':'88be578bd0fa017d0226b16df07bc52b6a94ac97',
 'timeseries_data_files/WIND/DAY_AHEAD_wind.csv':'371ff67e69bca9bfca861c0539be2da7c964cf81',
}
SCALES = (1.,1.15,1.25)
KEYS=['Year','Month','Day','Period']
PAIRS=((0,1),(0,2),(1,2))
METRICS=('copper_eue','copper_lole','network_eue','network_lole','isolated_eue','isolated_lole')

def git_blob(b): return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def acquire(root, fetch=False):
    root=Path(root); hashes={}
    for path,sha in FILES.items():
        dst=root/path
        if not dst.exists() and fetch:
            with urllib.request.urlopen(ROOT+path,timeout=90) as r: b=r.read()
            if git_blob(b)!=sha: raise ValueError(f'Upstream blob mismatch: {path}')
            dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(b)
        b=dst.read_bytes()
        if git_blob(b)!=sha: raise ValueError(f'Pinned blob mismatch: {path}')
        hashes[path]={'git_blob':sha,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
    return hashes

def load_model(root):
    root=Path(root); read=lambda name:pd.read_csv(root/name)
    bus,gen,branch=[read('SourceData/'+x+'.csv') for x in ('bus','gen','branch')]
    if (len(bus),len(gen),len(branch))!=(73,158,120): raise ValueError('Asset count')
    if not bus['Bus ID'].is_unique or not gen['GEN UID'].is_unique or not branch.UID.is_unique: raise ValueError('Duplicate ID')
    areas=bus.set_index('Bus ID').Area.to_dict(); g=gen.set_index('GEN UID')
    thermal=gen[gen.Fuel.isin(['Oil','Coal','NG','Nuclear'])]
    units=[]; names=[]
    for _,r in thermal.iterrows():
        c=float(r['PMax MW']); f=float(r['MTTF Hr']); m=float(r['MTTR Hr'])
        if c!=int(c) or min(c,f,m)<=0 or abs(m/(f+m)-float(r.FOR))>1e-10: raise ValueError('Conventional unit')
        units.append([areas[r['Bus ID']]-1,c,f,m]); names.append(r['GEN UID'])
    ties=[]; tie_names=[]
    for _,r in branch.iterrows():
        a,b=areas[r['From Bus']]-1,areas[r['To Bus']]-1
        if a!=b:
            ties.append([a,b,float(r['Cont Rating']),float(r['Perm OutRate']),float(r.Duration)]); tie_names.append(r.UID)
    paths=list(FILES)[5:]; load=read(paths[0]); n=len(load)
    times=pd.to_datetime(dict(year=load.Year,month=load.Month,day=load.Day))+pd.to_timedelta(load.Period-1,unit='h')
    if n!=8784 or not np.array_equal(times.to_numpy(),pd.date_range('2020-01-01',periods=n,freq='h').to_numpy()): raise ValueError('Noncontinuous chronology')
    l=load[['1','2','3']].to_numpy(float); renew=np.zeros_like(l); audit=[]
    if not np.isfinite(l).all() or (l<0).any(): raise ValueError('Load')
    seen=set()
    for path in paths[1:]:
        p=read(path)
        if not p[KEYS].equals(load[KEYS]): raise ValueError('Profile chronology '+path)
        cols=[x for x in p if x not in KEYS]; arr=p[cols].to_numpy(float)
        if set(cols)&seen or not np.isfinite(arr).all() or (arr<0).any(): raise ValueError('Renewable mapping')
        seen.update(cols)
        cap=g.loc[cols,'PMax MW'].to_numpy(float)
        if (arr>cap+1e-8).any(): raise ValueError('Profile over nameplate')
        for j,uid in enumerate(cols): renew[:,areas[g.loc[uid,'Bus ID']]-1]+=arr[:,j]
        audit.append({'file':path,'units':len(cols),'energy_mwh':float(arr.sum()),'max_over_nameplate_mw':float(np.maximum(arr-cap,0).max())})
    units=np.array(units,float); ties=np.array(ties,float)
    if len(units)!=73 or units[:,1].sum()!=8076 or len(ties)!=5 or len(seen)!=80: raise ValueError('Scope mismatch')
    return l,renew,units,ties,names,tie_names,audit

def copt(units):
    p=np.ones(1)
    for _,cap,mttf,mttr in units:
        c=int(cap)
        if c!=cap or min(c,mttf,mttr)<=0: raise ValueError('Bad unit')
        q=mttr/(mttf+mttr); z=np.zeros(len(p)+c)
        z[:len(p)]+=q*p; z[c:]+=(1-q)*p; p=z
    if not np.isclose(p.sum(),1,atol=1e-12): raise ValueError('COPT mass')
    return p

def exact_copper(load,renew,units):
    p=copt(units); d=(load-renew).sum(axis=1)
    k=np.ceil(d).astype(int)-1; ok=k>=0; k=np.clip(k,0,len(p)-1)
    f=np.cumsum(p)[k]; m=np.cumsum(p*np.arange(len(p)))[k]
    return float(np.where(ok,d*f-m,0).sum()),float(np.where(ok,f,0).sum())

def cut_ens(deficit,transfer):
    """Maximum deficient subset after cut capacity; exact lossless transport max-flow dual."""
    a,b,c=np.moveaxis(np.asarray(deficit),-1,0); ab,ac,bc=np.moveaxis(np.asarray(transfer),-1,0)
    return np.maximum.reduce([np.zeros_like(a),a+b+c,a-ab-ac,b-ab-bc,c-ac-bc,a+b-ac-bc,a+c-ab-bc,b+c-ab-ac])

def lp_ens(deficit,transfer):
    """Independent LP: use free curtailed supply to handle surplus at any node."""
    d=np.asarray(deficit,float); cap=np.asarray(transfer,float)
    A=np.zeros((3,9)); A[:,:3]=np.eye(3); A[:,3:6]=-np.eye(3)
    for i,(a,b) in enumerate(PAIRS): A[a,6+i]=-1; A[b,6+i]=1
    r=linprog(np.r_[np.ones(3),np.zeros(6)],A_eq=A,b_eq=d,bounds=[(0,None)]*6+[(-x,x) for x in cap],method='highs')
    if not r.success: raise RuntimeError(r.message)
    return float(r.fun)

def probs(f,r):
    q=f/(f+r); move=-np.expm1(-(f+r)); return q*move,(1-q)*move

def add_available(diff,cap,f,r,rng):
    """Stationary initial state, geometric hourly runs, exact sampled CTMC transitions."""
    p,q=probs(f,r); up=rng.random()>=p/(p+q); t=0; n=len(diff)-1
    while t<n:
        end=min(n,t+int(rng.geometric(p if up else q)))
        if up: diff[t]+=cap;diff[end]-=cap
        t=end;up=not up

def simulate(load,renew,units,ties,samples=256,seed=650704,scales=SCALES):
    rng=np.random.default_rng(seed); n=len(load); rows=[]
    for i in range(samples):
        gd=np.zeros((n+1,3)); td=np.zeros_like(gd)
        for a,c,f,r in units: add_available(gd[:,int(a)],c,1/f,1/r,rng)
        for a,b,c,f,r in ties: add_available(td[:,int(a+b-1)],c,f/8760,1/r,rng)
        g=np.cumsum(gd[:-1],axis=0); tr=np.cumsum(td[:-1],axis=0)
        for scale in scales:
            d=scale*load-renew-g; copper=np.maximum(d.sum(1),0); iso=np.maximum(d,0).sum(1); net=cut_ens(d,tr)
            if (net<copper-1e-8).any() or (net>iso+1e-8).any(): raise ValueError('Nested network bound')
            rows.append([i,scale,*[v for a in (copper,net,iso) for v in (a.sum(),(a>1e-8).sum())]])
    return pd.DataFrame(rows,columns=['replicate','scale',*METRICS])

def export_pras(root,load,renew,units,ties,names,tie_names):
    """Exchange CSV; PRAS integer-MW convention, independently rounded regional profiles."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(np.c_[load,renew],columns=['load1','load2','load3','renew1','renew2','renew3']).to_csv(root/'profiles.csv',index=False,float_format='%.12g')
    u=pd.DataFrame(units,columns=['area','mw','mttf','mttr']);u.insert(0,'name',names);u.to_csv(root/'units.csv',index=False)
    t=pd.DataFrame(ties,columns=['from','to','mw','occ_per_year','mttr']);t.insert(0,'name',tie_names);t.to_csv(root/'ties.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('external_benchmarks/rts_source'));p.add_argument('--fetch',action='store_true');p.add_argument('--samples',type=int,default=256);p.add_argument('--seed',type=int,default=650704);p.add_argument('--output',type=Path,default=Path('external_benchmarks/rts_v070c'));a=p.parse_args()
    if a.samples<2: p.error('samples >=2')
    hashes=acquire(a.data_dir,a.fetch);l,r,u,t,names,tn,audit=load_model(a.data_dir);a.output.mkdir(parents=True,exist_ok=True)
    exact=[{'scale':s,'eue':exact_copper(l*s,r,u)[0],'lole':exact_copper(l*s,r,u)[1]} for s in SCALES]
    mc=simulate(l,r,u,t,a.samples,a.seed);mc.to_csv(a.output/'annual.csv',index=False)
    summary=mc.groupby('scale')[list(METRICS)].agg(['mean','sem']);summary.to_csv(a.output/'summary.csv')
    # Separate integer-MW reference for PRAS; no silent mixing with real-valued profile results.
    rounded=[];rr=np.rint(r)
    for s in SCALES:
        ll=np.rint(l*s);e,h=exact_copper(ll,rr,u);rounded.append({'scale':s,'eue':e,'lole':h})
    pd.DataFrame(rounded).to_csv(a.output/'pras_exact.csv',index=False)
    rms=[]
    for s in SCALES:
        z=simulate(np.rint(l*s),rr,u,t,a.samples,a.seed,scales=(1.,));z['scale']=s;rms.append(z)
    pd.concat(rms).to_csv(a.output/'pras_matched_python.csv',index=False)
    export_pras(a.output/'exchange',l,r,u,t,names,tn)
    for scale in SCALES:
        np.savetxt(a.output/'exchange'/f'rounded_{round(scale*100)}.csv',np.c_[np.rint(l*scale),rr],fmt='%d',delimiter=',',header='load1,load2,load3,renew1,renew2,renew3',comments='')
    frozen=json.loads((Path(__file__).resolve().parents[2]/'results/v070c/source_connector_results.json').read_text()) if (Path(__file__).resolve().parents[2]/'results/v070c/source_connector_results.json').exists() else None
    if frozen is not None:
        for computed,reference in zip(exact,frozen['exact']):
            for k in ('eue','lole'):
                if not np.isclose(computed[k],reference[k],rtol=1e-8,atol=1e-8): raise ValueError(f'Exact benchmark disagreement: {computed} vs {reference}')
    result={'commit':COMMIT,'hours':len(l),'samples':a.samples,'seed':a.seed,'sources':hashes,'profiles':audit,'exact':exact,'rounded_exact':rounded,'peak_load_mw':float(l.sum(1).max()),'total_load_mwh':float(l.sum()),'capacity_mw':float(u[:,1].sum())}
    (a.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));print(summary)
if __name__=='__main__': main()
