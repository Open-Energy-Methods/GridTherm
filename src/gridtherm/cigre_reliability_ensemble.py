"""Expanded matched-year weather ablation, separate from policy factorial."""
from .cigre_reliability_refine import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.stats import t

def intervals(x):
    x=np.asarray(x);m=x.mean();half=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return m,m-half,m+half

def main():
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('--years',type=int,default=16);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',default='results/v069');a=p.parse_args();dest=Path(a.out);base=pd.read_csv(dest/'annual.csv');base=base[base.policy=='storage_PQ'].copy();rows=base.to_dict('records');jobs=[(i,m,'storage_PQ') for i in range(a.years) for m in MODES69 if not ((base.rep==i)&(base['mode']==m)).any()];start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs={pool.submit(run69,*j):j for j in jobs}
        for f in as_completed(fs):
            row,_=f.result();rows.append(row);print(len(rows),a.years*len(MODES69),fs[f],round(time.time()-start,1),flush=True);pd.DataFrame(rows).sort_values(['rep','mode']).to_csv(dest/'weather_annual.csv',index=False)
    x=pd.DataFrame(rows).pivot(index='rep',columns='mode',values='eens');x=x.loc[x.index<a.years];out=[]
    for first,second in [('matched_constant','independent_weather'),('independent_weather','shared_unaligned'),('shared_unaligned','shared_weather'),('matched_constant','shared_weather')]:
        for n in (4,8,16,32,64,128):
            if n>len(x):continue
            v=x.loc[x.index<n];m,l,h=intervals(v[second]-v[first]);out.append(dict(years=n,reference=first,comparison=second,mean=m,low=l,high=h))
    pd.DataFrame(out).to_csv(dest/'weather_paired.csv',index=False)
    pd.DataFrame(rows).groupby('mode')[['eens','lole','both_down','q_hours']].mean().to_csv(dest/'weather_summary.csv')
if __name__=='__main__':main()
