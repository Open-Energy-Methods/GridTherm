"""Research figures generated from saved reproducible numerical results."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    p=Path('results/v042');d=pd.read_csv(p/'rolling_macro_summary.csv');fig,ax=plt.subplots(figsize=(8,4.5))
    for (m,c),g in d.groupby(['method','calibration']):ax.plot(g.horizon,g.mean_coverage*100,marker='o',label=f'{m} · {c}')
    ax.axhline(90,ls='--',label='nominal 90%');ax.set_xscale('log');ax.set_xticks([6,24,72,168],[6,24,72,168]);ax.set(xlabel='Horizon [h]',ylabel='Mean marginal coverage [%]',ylim=(60,100),title='Rolling-origin development evaluation, May–December 2024');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(p/'rolling_coverage.png',dpi=180);plt.close(fig)
    d=pd.read_csv(p/'sign_metrics.csv');fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(4);cad=[1,24,168,0]
    for k,(m,g) in enumerate(d.groupby('model')):ax.bar(x+(k-.5)*.35,g.set_index('cadence').loc[cad].rmse,width=.35,label=m)
    ax.set_xticks(x,['Hourly','Daily','Weekly','None']);ax.set(ylabel='Force RMSE [kN]',title='Structural sign sensitivity: reused Q4 development period');ax.legend();fig.tight_layout();fig.savefig(p/'sign_comparison.png',dpi=180);plt.close(fig)
    d=pd.read_csv(p/'gap_blocked_metrics.csv');fig,ax=plt.subplots(figsize=(8,4.5))
    for (m,c),g in d.query("kind=='rw'").groupby(['mode','calibration']):ax.plot(g.length,g.coverage90*100,marker='o',label=f'{m} · {c}')
    ax.axhline(90,ls='--');ax.set_xscale('log');ax.set(xlabel='Withheld gap duration [h]',ylabel='Pointwise interval coverage [%]',title='Q4 artificial gaps; July–September calibration');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(p/'gap_coverage.png',dpi=180);plt.close(fig)
    d=pd.read_csv(p/'sbc_ranks.csv');fig,axs=plt.subplots(2,4,figsize=(11,6),sharex=True,sharey=True)
    for a,(name,g) in zip(axs.ravel(),d.groupby('parameter')):a.hist(g['rank'],bins=np.linspace(0,1,11));a.axhline(8,ls='--');a.set_title(name,fontsize=9)
    axs.ravel()[-1].axis('off');fig.suptitle('Simulation-based calibration: 80 prior-generated datasets');fig.tight_layout();fig.savefig(p/'sbc_ranks.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
