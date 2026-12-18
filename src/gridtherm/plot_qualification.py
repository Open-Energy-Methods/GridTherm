"""Regenerate qualification figures from CSV/JSON outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(out='results/v020'):
    out=Path(out);p=pd.read_csv(out/'predictions.csv');m=pd.read_csv(out/'metrics.csv');d=json.loads((out/'identifiability.json').read_text());pr=pd.read_csv(out/'profile.csv');ab=pd.read_csv(out/'ablation.csv')
    fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for i,k in enumerate(['top_oil_c','lv_hot_c']):
        ax[i].plot(p.elapsed_h/24,p['measured_'+k],label='Measured',color='black',lw=1.5)
        for n in d:ax[i].plot(p.elapsed_h/24,p[n+'_'+k],label=n,lw=.9)
        ax[i].axvline(8,ls='--',color='gray');ax[i].set_ylabel(k+' (°C)');ax[i].grid(alpha=.2)
    ax[0].legend(ncol=3,fontsize=8);ax[1].set_xlabel('Elapsed days');fig.suptitle('2023 thermal architecture comparison | development replay after day 8');fig.tight_layout();fig.savefig(out/'thermal_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.semilogx(pr.fixed_value,100*(pr.rss/pr.rss.min()-1),marker='o');ax.set(xlabel='Fixed M2 coupling b (1/h)',ylabel='Training RSS increase (%)',title='Profile objective: other parameters reoptimised');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'profile.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));v=ab.pivot(index='configuration',columns='target',values='rmse').reindex(['top_lv','plus_bottom','plus_hv']);v.plot.bar(ax=ax,rot=0);ax.set(ylabel='Development-holdout RMSE (K)',title='Same five-state model, different calibration observations');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/'ablation.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
