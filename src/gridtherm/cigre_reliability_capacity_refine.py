"""Re-estimate two locational capacity curves with the revised P-Q policy.
Four paired years; grid-dependent local offset comparator, no island supply.
"""
from .cigre_reliability_refine import *
from .cigre_capacity_pilot import crossing
from concurrent.futures import ProcessPoolExecutor,as_completed

BUSES=(0,9); LEVELS=(.25,.5,1.,2.,4.)
def task(rep,bus,level,kind):
    row,_=run69(rep,'shared_weather','storage_PQ' if kind=='ELCC' else 'der_ranked',extra=level if kind=='ELCC' else 0.,bus_extra=bus,firm=level if kind!='ELCC' else 0.)
    return dict(row,kind=kind,bus=bus+1,mw=level)

def main():
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);p.add_argument('--out',default='results/v069');a=p.parse_args();dest=Path(a.out);base=pd.read_csv(dest/'annual.csv');base=base[base['mode']=='shared_weather'];rows=[];jobs=[(rep,b,l,k) for rep in range(4) for b in BUSES for l in LEVELS for k in ('ELCC','firm_local_offset')];start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(task,*j):j for j in jobs}
        for f in as_completed(fs):
            rows.append(f.result());print(len(rows),len(jobs),fs[f],round(time.time()-start,1),flush=True);pd.DataFrame(rows).sort_values(['rep','kind','bus','mw']).to_csv(dest/'capacity_annual.csv',index=False)
    curves=[];cross=[];df=pd.DataFrame(rows)
    for bus in BUSES:
        for kind,pol,ref,inc in [('ELCC','storage_PQ','der_ranked',True),('firm_local_offset','der_ranked','storage_PQ',False)]:
            x=df[(df.bus==bus+1)&(df.kind==kind)];b=base[base.policy==pol].assign(mw=0.);t=base[base.policy==ref].set_index('rep').eens;v=pd.concat([x,b]).pivot(index='rep',columns='mw',values='eens').sort_index();t=t.loc[v.index].to_numpy();target=t.mean();mw=v.columns.to_numpy();means=v.mean().to_numpy();value,status=crossing(mw,means,target,inc);rng=np.random.default_rng(6903);boot=[]
            for i in range(2000):
                j=rng.integers(0,len(t),len(t));z,_=crossing(mw,v.to_numpy()[j].mean(0),t[j].mean(),inc)
                if np.isfinite(z):boot.append(z)
            curves.extend(dict(kind=kind,bus=bus+1,mw=x,eens=y,target=target) for x,y in zip(mw,means));cross.append(dict(kind=kind,bus=bus+1,value_mw=value,status=status,bootstrap_valid_fraction=len(boot)/2000,conditional_low=np.quantile(boot,.025) if boot else np.nan,conditional_high=np.quantile(boot,.975) if boot else np.nan))
    pd.DataFrame(curves).to_csv(dest/'capacity_curves.csv',index=False);pd.DataFrame(cross).to_csv(dest/'capacity_crossings.csv',index=False);print(pd.DataFrame(cross).to_string(index=False),flush=True)
if __name__=='__main__':main()
