from pathlib import Path
import pandas as pd
from gridtherm.cigre_mpc_v080a3 import Rating,replay

def main():
    rows=[]
    for event in ('none','T1','line'):
        for rating in (Rating(0,0,0),Rating(),Rating(2,3,2.4),Rating(2,6,2.4)):
            rows.extend(replay('hot',event,rating,hours=3,start=28,refine=False))
    df=pd.DataFrame(rows);out=Path(__file__).parent
    df.to_csv(out/'hourly.csv',index=False)
    summary=df.groupby(['event','power','energy']).agg(ens=('ens','sum'),charge=('charge','sum'),discharge=('discharge','sum'),hot=('hot','max'),oil=('oil','max'),balance=('balance','max'),solver_difference=('solver_difference','max'),fallback=('status',lambda s:(s=='fallback').sum())).reset_index()
    summary.to_csv(out/'summary.csv',index=False);print(summary.to_string(index=False))
if __name__=='__main__':main()
