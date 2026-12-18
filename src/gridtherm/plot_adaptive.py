"""Render v0.5.1 results, without changing analysis outputs."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    out=Path('results/v051');s=pd.read_csv(out/'continuous_summary.csv');z=s.query('threshold==260 and ratio==5');fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,mode in zip(axes,['archive_assisted','frozen']):
        g=z[z['mode']==mode]
        for family,criterion,label in [('adaptive','mean','Adaptive, mean'),('adaptive','worst_block_regret','Adaptive, block regret'),('fixed','mean','Selected fixed'),('reference_24','constant','Daily reference'),('reference_0','constant','No new readings')]:
            v=g[(g.family==family)&(g.criterion==criterion)];ax.plot(v.cost,v.total_per_hour,marker='o',label=label)
        ax.set(title=mode.replace('_',' ').capitalize(),xlabel='Cost per attempted reading [normalised units]');ax.grid(alpha=.2)
    axes[0].set_ylabel('Total loss per scored hour');axes[0].legend(fontsize=8);fig.suptitle('Continuous monitoring: 260 kN threshold, missed-event penalty 5×\nHypothetical research loss; reused 2024 development data');fig.tight_layout();fig.savefig(out/'continuous_cost.png',dpi=150);plt.close(fig)
    f=pd.read_csv(out/'continuous_folds.csv').query('threshold==260 and ratio==5 and cost==0.1 and mode=="archive_assisted"');fig,ax=plt.subplots(figsize=(9,4.5))
    for family,criterion,label in [('adaptive','mean','Adaptive'),('adaptive','worst_block_regret','Adaptive, block regret'),('reference_24','constant','Daily'),('fixed','mean','Selected fixed')]:
        v=f[(f.family==family)&(f.criterion==criterion)];ax.plot(v.month,v.total/v.n,marker='o',label=label)
    ax.set(ylabel='Total loss per scored hour',title='Monthly outcomes of continuous policies (hypothetical cost 0.10)');ax.legend();ax.grid(alpha=.2);fig.autofmt_xdate();fig.tight_layout();fig.savefig(out/'continuous_monthly.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
