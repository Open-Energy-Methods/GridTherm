"""Independent four-seed storage closure on raw 9480-hour records."""
from pathlib import Path
import sys,gzip,json,pandas as pd,numpy as np
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'gt230'))
from annual_closure import balance

def run():
    out=[]
    for seed in range(45900,45904):
        for mode in ('ranked','refined','adaptive'):
            if mode=='ranked':
                path=OUT.parent/'gt228'/'annual_ranked_45900.csv.gz' if seed==45900 else Path(f'cache228/annual_full_{seed}_ranked.csv.gz')
                f=pd.read_csv(path)
            else:
                root=OUT.parent/'gt229'/'checkpoints' if seed==45900 else OUT/'snapshot_9480'
                p=root/f'annual_full_{seed}_{mode}.csv.checkpoint.json.gz'
                f=pd.DataFrame(json.load(gzip.open(p,'rt'))['rows'])
            assert len(f)==9480 and np.array_equal(f.score,np.arange(9480)>=720)
            out.extend(dict(seed=seed,mode=mode,**r) for r in balance(f,720))
    d=pd.DataFrame(out);assert len(d)==36
    d.to_csv(OUT/'audit_9480'/'annual_energy_ledger.csv',index=False)
    print('energy ledger rows',len(d),'max SOC balance residual',d.SOC_balance_residual_MWh.abs().max())
    return d
if __name__=='__main__':run()
