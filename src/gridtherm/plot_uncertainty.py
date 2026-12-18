"""Plot the uncertainty experiment from saved results."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    p=Path('results/v040'); s=pd.read_csv(p/'state_metrics.csv'); t=pd.read_csv(p/'thermal_intervals.csv'); x=pd.read_csv(p/'state_predictions.csv',index_col=0,parse_dates=True).loc['2024-10-01':'2024-10-14'];
    fig,ax=plt.subplots(figsize=(11,4.6));ax.plot(x.index,x.observed_kn,label='Measured',lw=1);ax.plot(x.index,x.baseline_kn,label='Fixed baseline',lw=1);ax.plot(x.index,x['24h_mean'],label='OU, daily updates',lw=1);ax.fill_between(x.index,x['24h_lo'],x['24h_hi'],alpha=.18,label='Nominal 90% predictive interval');ax.set_ylabel('Clamping force [kN]');ax.set_title('Chronological development evaluation: first two weeks of Q4');ax.legend(ncol=2);fig.autofmt_xdate();fig.tight_layout();fig.savefig(p/'force_daily.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); periods=[1,24,168,0]; labels=['Hourly','Daily','Weekly','No Q4 updates'];
    for model,label in [('fixed_baseline','Fixed baseline'),('ou','OU'),('rw_reference','Random walk'),('last_residual','Last residual')]:
        rows=s[s.model==model].set_index('period_h').loc[periods];ax.plot(labels,rows.rmse,marker='o',label=label)
    ax.set_ylabel('RMSE [kN]');ax.set_title('Effect of force-observation cadence');ax.legend();fig.tight_layout();fig.savefig(p/'force_cadence.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));q=t[t.split=='development_Q4'];labs=['Top oil','Bottom oil','HV mid-spot','LV mid-spot'];idx=np.arange(4)
    for i,method in enumerate(['raw','validation_scaled']):ax.bar(idx+(i-.5)*.34,100*q[q.method==method].coverage90,.34,label=method.replace('_',' '))
    ax.axhline(90,ls='--',label='Nominal 90%');ax.set_xticks(idx,labs);ax.set_ylim(0,105);ax.set_ylabel('Empirical coverage [%]');ax.set_title('Thermal predictive intervals on reused Q4 period');ax.legend();fig.tight_layout();fig.savefig(p/'thermal_coverage.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
