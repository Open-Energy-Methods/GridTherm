"""Describe thermal peaks by exogenous exposure, never infer unobserved risk."""
from pathlib import Path
import gzip,json
import numpy as np
import pandas as pd
from recover import OUT,name


def summarize(seed,target,masks,previous=None):
    n=target-720;out=[]
    for mode in ('ranked','refined','adaptive'):
        if mode=='ranked':f=pd.read_csv(Path('cache228')/f'annual_full_{seed}_ranked.csv.gz').iloc[:target]
        else:f=pd.DataFrame(json.loads(gzip.decompress((OUT/f'snapshot_{target}'/name(seed,mode)).read_bytes()))['rows'])
        assert len(f)==target and np.array_equal(f.h,np.arange(target));f=f[f.score].reset_index(drop=True);assert len(f)==n
        for scope,start in [('cumulative',0),('new_interval',max(0,n-1008) if previous is None else previous)]:
            for k,mask in masks.items():
                g=f.iloc[start:].loc[mask[start:n]];c=len(g)
                out.append(dict(seed=seed,mode=mode,scope=scope,stratum=k,observed_hours=c,
                    max_actual_hot_C=float(g.hot.max()) if c else np.nan,max_actual_oil_C=float(g.oil.max()) if c else np.nan,
                    minimum_hot_margin_K=float(109-g.hot.max()) if c else np.nan,minimum_oil_margin_K=float(94-g.oil.max()) if c else np.nan,
                    thermal_limit_violations=int(g.over.sum()),margin_violations=int(g.over_margin.sum())))
    return out
