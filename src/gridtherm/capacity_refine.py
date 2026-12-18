"""Preliminary capacity curve refinement, exact rate sensitivity, and reporting."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import pandas as pd
from . import reliability as r
from . import capacity_value as c

# Refinement chosen after the coarse grid; it resolves crossings, not policy tuning.
EXTRA={('combined','elcc'):[4.25,4.5,5.],('combined','firm_equivalent'):[3.25,3.5],('thermal','elcc'):[.625,.75],('thermal','firm_equivalent'):[.375,.625],('storage','elcc'):[2.125,2.25,2.5],('storage','firm_equivalent'):[1.75,2.25,2.5,2.75]}

def exact_rates(failure,repair):
    states=np.array(list(product((0,1),repeat=4)))
    ps=np.array([[r.ct_transition(r.LAM[w,k]*failure,r.MU[w,k]*repair) for k in range(3)] for w in range(2)])
    P=np.array([[r.WEATHER[x[0],y[0]]*np.prod([ps[x[0],k,x[k+1],y[k+1]] for k in range(3)]) for y in states] for x in states]);pi=r.stationary(P);top=(1-states[:,1])+2*(1-states[:,2])+4*(1-states[:,3]);loss=r.exact_network('shared_weather')['loss_by_topology'][top]
    return dict(unavailability_T1=pi@states[:,1],unavailability_tie=pi@states[:,3],joint_transformer_down=pi@(states[:,1]*states[:,2]),exact_eens=r.HOURS*(pi@loss),exact_lole=r.HOURS*(pi@(loss>1e-7)))

def refine(out='results/v064'):
    out=Path(out);a=pd.read_csv(out/'capacity_annual.csv');original=a[a.mw.isin(c.GRID)].copy();new=[];mat=r.matrices()
    for (mode,rep),g in original.groupby(['mode','year']):
        tr=r.trajectory(int(rep),mode);cache={}
        for (contrast,kind),d in g.groupby(['contrast','kind']):
            ref,resource=c.CONTRASTS[contrast];target={k:d['target_'+k].iloc[0] for k in c.METRICS}
            for mw in EXTRA[contrast,kind]:
                p=resource if kind=='elcc' else ref;delta=mw if kind=='elcc' else 0.;firm=mw if kind!='elcc' else 0.;key=(p,delta,firm)
                if key not in cache:cache[key]=c.evaluate(tr,mat,p,delta,firm)
                new.append(dict(year=rep,mode=mode,contrast=contrast,kind=kind,mw=mw,**cache[key],**{'target_'+k:target[k] for k in c.METRICS}))
        if (rep+1)%8==0:print('refinement',mode,rep+1,flush=True)
    a=pd.concat([original,pd.DataFrame(new)],ignore_index=True).sort_values(['mode','contrast','kind','year','mw']);a.to_csv(out/'capacity_annual.csv',index=False);c.summarize(out)
    pd.DataFrame([dict(failure_factor=f,repair_factor=m,**exact_rates(f,m)) for f,m in ((.5,1),(1,.5),(1,1),(1,2),(2,1))]).to_csv(out/'exact_rate_sensitivity.csv',index=False)
    # Audit crossing brackets and monotonicity separately from sampling uncertainty.
    curves=pd.read_csv(out/'capacity_curves.csv');br=[]
    for keys,g in curves.groupby(['mode','contrast','kind','metric']):
        g=g.sort_values('mw');inc=keys[2]=='elcc';z=(1 if inc else -1)*(g['mean']-g.target);i=np.flatnonzero(z.to_numpy()>=0);j=int(i[0]) if len(i) else -1
        br.append(dict(zip(['mode','contrast','kind','metric'],keys),lower_mw=g.mw.iloc[max(0,j-1)] if j>=0 else g.mw.iloc[-1],upper_mw=g.mw.iloc[j] if j>=0 else np.nan,lower_risk=g['mean'].iloc[max(0,j-1)] if j>=0 else g['mean'].iloc[-1],upper_risk=g['mean'].iloc[j] if j>=0 else np.nan,monotone=bool(np.all(np.diff(z)>=-1e-8))))
    pd.DataFrame(br).to_csv(out/'crossing_brackets.csv',index=False)
    plot(out)

def plot(out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    curves=pd.read_csv(out/'capacity_curves.csv');fig,ax=plt.subplots(figsize=(8,5))
    for contrast,g in curves[(curves['mode']=='shared_weather')&(curves.kind=='elcc')&(curves.metric=='eens')].groupby('contrast'):
        ax.plot(g.mw,g.paired_difference,marker='o',label=contrast);ax.fill_between(g.mw,g.lo,g.hi,alpha=.12)
    ax.axhline(0,color='black',linewidth=.8);ax.set(xlabel='Additional constant total demand (MW)',ylabel='Paired EENS difference (MWh/year)',title='Equal-risk additional demand | shared weather');ax.legend();fig.tight_layout();fig.savefig(out/'elcc_curves.png',dpi=150);plt.close(fig)
    w=pd.read_csv(out/'weather_decomposition.csv');w=w[w.metric=='eens'];fig,ax=plt.subplots(figsize=(8,4));labels=['Weather persistence','Cross-asset correlation','Weather–demand alignment','Total contrast'];ax.errorbar(w['mean'],np.arange(len(w)),xerr=[w['mean']-w.lo,w.hi-w['mean']],fmt='o',capsize=3);ax.axvline(0,color='black',linewidth=.8);ax.set_yticks(range(len(w)),labels);ax.set(xlabel='Paired EENS change (MWh/year)',title='Weather-risk decomposition | 128 years');fig.tight_layout();fig.savefig(out/'weather_decomposition.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v064');args=ap.parse_args();refine(args.out)
