"""Rebuild paired contrasts and plots from frozen deterministic scenario results."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    p=Path('results/v067');s=pd.read_csv(p/'scenario_metrics.csv');v=s.pivot(index=['weather','event'],columns='policy',values='ens_mwh');pairs=[('static_no_der','thermal_no_der'),('thermal_no_der','thermal_der'),('thermal_der','thermal_der_storage'),('thermal_der_storage','coordinated'),('coordinated','perfect_coordinated'),('static_no_der','coordinated')];rows=[]
    for a,b in pairs:
        d=v[a]-v[b];rows.append(dict(reference=a,candidate=b,n=len(d),mean_reduction_mwh=d.mean(),relative_reduction_pct=100*d.mean()/v[a].mean(),minimum_reduction=d.min(),maximum_reduction=d.max(),wins=int((d>1e-6).sum()),losses=int((d<-1e-6).sum()),ties=int((abs(d)<=1e-6).sum())))
    pd.DataFrame(rows).to_csv(p/'paired.csv',index=False)
    order=['static_no_der','thermal_no_der','thermal_der','thermal_der_storage','coordinated','perfect_coordinated'];labels=['Static','Thermal','+ renewables','+ battery P–Q','+ task shifting','Perfect horizon'];values=v[order].mean()
    fig,ax=plt.subplots(figsize=(8,4.2));bars=ax.barh(labels,values);ax.invert_yaxis();ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_xlabel('Mean ENS per 48 h scenario (MWh)');ax.set_title(f'CIGRE MV | {len(v)} matched deterministic scenarios');ax.set_xlim(0,values.max()*1.16);fig.tight_layout();fig.savefig(p/'policy_comparison.png',dpi=180);plt.close(fig)
    h=pd.read_csv(p/'hourly.csv');d=h[(h.weather=='hot')&(h.event=='T1')&(h.policy=='coordinated')];fig,axs=plt.subplots(3,1,figsize=(9,7),sharex=True);axs[0].plot(d.hour,d.requested_mw,label='Base demand');axs[0].plot(d.hour,d.requested_mw-d.base_ens_mwh,label='Served base demand');axs[0].set_ylabel('MW');axs[0].legend();axs[1].plot(d.hour,d.soc_mwh,label='Battery SOC');axs[1].set_ylabel('MWh');axs[1].legend();axs[2].plot(d.hour,d.peak_hot,label='Hot spot');axs[2].plot(d.hour,d.peak_oil,label='Top oil');axs[2].axhline(110,ls='--',label='Hot-spot limit');axs[2].set_ylabel('°C');axs[2].set_xlabel('Hour');axs[2].legend(ncol=3,fontsize=8)
    for ax in axs:ax.axvspan(28,36,alpha=.12);ax.grid(alpha=.2)
    fig.suptitle('Hot weather, T1 outage: coordinated rolling policy');fig.tight_layout();fig.savefig(p/'hot_T1.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
