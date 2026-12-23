"""Restore the new recovery branch from its standalone column checkpoint."""
from pathlib import Path
import sys,json
OUT=Path(__file__).resolve().parent;DEV=OUT.parent
sys.path[:0]=[str(DEV/'gt231b'),str(DEV/'gt229')]
from codec import decode,digest
from recover import name,write,compare_rows,SEEDS,MODES
from resume import validated
from audit import case_inputs,experiment_inputs
import gzip

def restore(payload,index):
    idx=json.loads(Path(index).read_text());groups=decode(Path(payload).read_bytes()); assert len(groups)==len(idx['records'])==6
    plans=[]
    for r,data in zip(idx['records'],groups):
        seed,mode=r['seed'],r['mode'];assert len(data['rows'])==r['hours'] and digest(data['rows'])==r['sha256']
        p=Path('cache228')/name(seed,mode);p.parent.mkdir(exist_ok=True)
        temp=p.with_suffix('.validate.gz');write(temp,data)
        inp=case_inputs('annual','full',seed);sensor=experiment_inputs(seed,'stress' if seed%2==0 else 'sampled',len(inp[3]),inp[-1])
        try:validated(temp,('annual','full',seed,mode),inp,sensor)
        finally:temp.unlink()
        if p.exists():
            old=json.loads(gzip.decompress(p.read_bytes()));assert old['fingerprint']==data['fingerprint'];n=min(len(old['rows']),len(data['rows']));compare_rows(old['rows'][:n],data['rows'][:n]);
            if len(old['rows'])>=len(data['rows']):continue
        plans.append((p,data))
    for p,data in plans:write(p,data);print('restored',p,len(data['rows']))
if __name__=='__main__':restore(*sys.argv[1:])
