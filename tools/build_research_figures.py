#!/usr/bin/env python3
"""Regenerate manuscript figures from frozen CSVs, not from prose values."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def build(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':300,'svg.fonttype':'none','font.family':'DejaVu Sans','axes.grid':False})
    blue='#345c7d'; gold='#b17b42'; teal='#398076'; gray='#687782'
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    p=root/'results';d=pd.read_csv(p/'v070a/annual.csv');a=d.pivot(index='rep',columns='policy',values='ens');fig,ax=plt.subplots(figsize=(6.6,3.8));x=np.arange(len(a));ax.bar(x-.18,a.ranked_069,.36,label='v0.6.9 ranked',color=blue);ax.bar(x+.18,a.ranked_seed_070a,.36,label='Seed recovery',color=teal);ax.set(xticks=x,xticklabels=[f'Year {i+1}' for i in x],ylabel='Annual unserved energy (MWh)',title='Signed-seed recovery: matched annual risk');ax.legend(frameon=False);save(fig,'01_dispatch')
    d=pd.read_csv(p/'v070b/convergence.csv');fig,ax=plt.subplots(figsize=(6.6,3.8));ax.errorbar(d.n,d.difference,yerr=[d.difference-d.low,d.high-d.difference],fmt='o-',color=blue,capsize=4);ax.axhline(0,color=gray,ls='--',lw=1);ax.set(xlabel='Matched annual replicates',ylabel='Shared − constant EENS (MWh/year)',title='Weather correlation: paired 95% t intervals',xticks=d.n);save(fig,'02_convergence')
    d=pd.read_csv(p/'v070e/pras_screen_reported.csv');fig,ax=plt.subplots(figsize=(7.1,5.6));labels=[];y=np.arange(12);a=d[d.stage=='initial'].reset_index(drop=True);b=d[d.stage=='final'].reset_index(drop=True)
    for i,r in a.iterrows(): labels.append(f'{r.scale:.2f} · {r["mode"]} · {r.metric.upper()}')
    for frame,off,c,name in [(a,-.17,gold,'Initial 256 / 1,024'),(b,.17,blue,'Expanded 4,096 / 4,096')]:
        z=frame.combined_z.abs();ax.barh(y+off,z.fillna(0),.32,color=c,label=name)
        for i in np.flatnonzero(z.isna()):ax.text(.04,y[i]+off,'unresolved',fontsize=8,va='center',color=c)
    ax.axvline(3,color=gray,ls='--');ax.set(yticks=y,yticklabels=labels,xlabel='Absolute combined standard-error difference',title='RTS-GMLC cross-software screen (reported execution)');ax.invert_yaxis();ax.legend(frameon=False,loc='lower right');save(fig,'03_pras_screen')
    d=pd.read_csv(p/'v070d/rts_exact_connector.csv');d=d[~d.rounded];fig,axs=plt.subplots(1,2,figsize=(8,3.9),sharey=True)
    for ax,(scale,z) in zip(axs,d.groupby('scale')):
        z=z.set_index('kind').loc[['firm400','outage400','wind400']];x=np.arange(3);ax.bar(x-.18,z.efc_mw,.36,color=blue,label='EFC');ax.bar(x+.18,z.elcc_mw,.36,color=teal,label='ELCC');ax.set(xticks=x,xticklabels=['Firm','10% FOR','Wind'],title=f'Demand +{(scale-1)*100:.0f}%');ax.set_ylim(0,440);ax.axhline(400,ls=':',color=gray)
    axs[0].set_ylabel('EUE-based capacity value (MW)');axs[0].legend(frameon=False);fig.suptitle('Exact 400 MW addition: resource and risk dependence');save(fig,'04_capacity')
    d=pd.read_csv(p/'v070d/cigre_curves.csv');d=d[(d['kind']=='ELCC')&(d.metric=='eens')&(d['mode']=='shared_weather')];fig,ax=plt.subplots(figsize=(6.6,4.0));
    for (bus,z),c in zip(d.groupby('bus'),[blue,gold,teal]):z=z.sort_values('mw');ax.plot(z.mw,z.risk,'o-',ms=3,label=f'Bus {bus}',color=c)
    ax.axhline(d.target.iloc[0],ls='--',color=gray,label='No-storage EENS target');ax.set(xlabel='Added constant local demand (MW)',ylabel='Mean EENS (MWh/year)',title='Locational ELCC: four paired years');ax.legend(frameon=False);save(fig,'05_locational')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);x=a.parse_args();build(ROOT,x.output)
