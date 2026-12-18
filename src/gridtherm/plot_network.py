"""Summarise the distinction between transport planning and AC screening."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=Path('results/v060');d=pd.read_csv(p/'ac_screen_summary.csv').set_index('policy')
    order=['static','static_flex','thermal','thermal_storage','thermal_shift','thermal_flex','thermal_margin_flex','thermal_envelope_flex'];d=d.loc[order]
    names=['Static','Static + flexibility','Thermal','Thermal + storage','Thermal + shifting','Thermal + flexibility','5 K margin + flexibility','Envelope + flexibility']
    fig,ax=plt.subplots(figsize=(10,5.5));y=range(len(d));ax.barh([i-.18 for i in y],d.any_electrical_violation_hours/d.hours*100,height=.35,label='AC electrical violation');ax.barh([i+.18 for i in y],d.thermal_violation_hours/d.hours*100,height=.35,label='AC-current thermal violation');ax.set_yticks(list(y),names);ax.invert_yaxis();ax.set_xlabel('Share of scenario-hours (%)');ax.set_title('Nonlinear AC screening of transport-model schedules');ax.grid(axis='x',alpha=.2);ax.legend(loc='lower right');fig.tight_layout();fig.savefig(p/'ac_screen.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
