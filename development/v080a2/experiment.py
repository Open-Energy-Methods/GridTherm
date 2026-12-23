import csv
from pathlib import Path
import numpy as np
from gridtherm.storage_mpc import replay,persistence,seasonal
from gridtherm.storage_oracle import solve

def main():
    rows=[]
    for seed in range(100,120):
        rng=np.random.default_rng(seed); t=np.arange(96)
        net=.25+1.6*np.sin(2*np.pi*(t-8)/24)+rng.normal(0,.65,len(t))
        for p,e in [(1,3),(2,3),(2,6)]:
            for name,forecast in [('persistence',persistence),('seasonal',seasonal)]:
                r=replay(net,forecast,p,e)
                oracle=solve(net,p,e,terminal=r['soc'][-1])['eens']
                assert oracle<=r['eens']+1e-7
                rows.append(dict(seed=seed,power=p,energy=e,policy=name,eens=r['eens'],lole=r['lole'],terminal=r['soc'][-1],matched_oracle=oracle,regret=r['eens']-oracle))
    with Path(__file__).with_name('results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
