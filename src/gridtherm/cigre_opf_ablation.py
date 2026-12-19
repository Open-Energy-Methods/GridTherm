"""Frozen static case ablation: radius tuning vs recentering; multistart NLP."""
from pathlib import Path
import numpy as np
import pandas as pd
from .cigre_mv import DEMAND,circuit,dispatch,check
from .cigre_study import TOPOLOGIES,RADIUS
from .cigre_opf import adaptive,nonlinear

def main():
    rng=np.random.default_rng(6606);rows=[]
    for name,top in TOPOLOGIES.items():
        for j in range(8):
            factor=(.65,.85,1.,1.15)[j%4];d=DEMAND*factor if j<4 else DEMAND*factor*rng.uniform(.8,1.2,14)
            f,_=dispatch(d,top,RADIUS);g=f.copy();rad=RADIUS
            for r in (.09,.12,.20,.25):
                try:h,_=dispatch(d,top,r)
                except RuntimeError:continue
                if d.real@h>d.real@g+1e-8:g=h;rad=r
            a,_=adaptive(d,top);solutions=[];statuses=[]
            for start in (f,a,g*.7):
                h,m=nonlinear(d,top,start=start);assert not check(d*h,top)[1];solutions.append(d.real@h);statuses.append(m['success'])
            rows.append(dict(topology=name,case=j,factor=factor,fixed=d.real@f,radius_only=d.real@g,best_radius=rad,centered=d.real@a,nlp_fixed_start=solutions[0],nlp_adaptive_start=solutions[1],nlp_reduced_start=solutions[2],nlp_best=max(solutions),nlp_successes=sum(statuses)))
    pd.DataFrame(rows).to_csv(Path('results/v066/static_ablation.csv'),index=False)
if __name__=='__main__':main()
