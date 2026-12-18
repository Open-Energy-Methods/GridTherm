import pandas as pd
import matplotlib.pyplot as plt

def main():
    p='results/v030/'
    d=pd.read_csv(p+'annual_thermal_predictions.csv',index_col=0,parse_dates=True).loc['2024-10-01':].asfreq('h')
    fig,axs=plt.subplots(4,1,figsize=(11,8),sharex=True)
    for ax,t in zip(axs,['top_oil_c','bottom_oil_c','hv_mid_c','lv_mid_c']):
        ax.plot(d.index,d['measured_'+t],lw=.7,label='Measured');ax.plot(d.index,d['simulated_'+t],lw=.7,label='Simulated');ax.set_ylabel(t.replace('_c','').replace('_',' ')+' [°C]')
    axs[0].legend();fig.suptitle('October–December 2024 conditional thermal replay');fig.tight_layout();fig.savefig(p+'annual_thermal.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
