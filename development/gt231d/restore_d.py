"""Reconstruct D from A/B/C with exact row digests."""
from pathlib import Path
import sys,json,gzip,lzma
OUT=Path(__file__).resolve().parent
A=OUT.parent/'gt231'; B=OUT.parent/'gt231b'; C=OUT.parent/'gt231c'
sys.path[:0]=[str(C),str(B),str(A)]
from codec import digest,decode
from restore_b import reconstruct,select,validated,case_inputs,experiment_inputs
from restore_c import KEYS,apply_layer,load_b

def load_c():
    idx=json.loads((C/'index.json').read_text())
    return apply_layer(load_b(),idx['records'],decode((C/'suffix.bin.xz').read_bytes()))

def restore():
    idx=json.loads((OUT/'index.json').read_text())
    full=apply_layer(load_c(),idx['records'],decode((OUT/'suffix.bin.xz').read_bytes()))
    plans=[]
    for (seed,mode),data in sorted(full.items()):
        inp=case_inputs('annual','full',seed)
        sensor=experiment_inputs(seed,'stress' if seed%2==0 else 'sampled',len(inp[3]),inp[-1])
        name=f'annual_full_{seed}_{mode}.csv.checkpoint.json.gz'
        saved=A/'checkpoints';cache=Path('cache228')
        saved.mkdir(exist_ok=True);cache.mkdir(exist_ok=True)
        tmp=saved/(name+'.validate.tmp')
        try:
            with gzip.open(tmp,'wt') as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
            validated(tmp,('annual','full',seed,mode),inp,sensor)
        finally:tmp.unlink(missing_ok=True)
        for path in (saved/name,cache/name):
            prev=validated(path,('annual','full',seed,mode),inp,sensor) if path.exists() else None
            plans.append((path,select(prev,data)))
    for path,data in plans:
        tmp=path.with_suffix('.restore.tmp')
        with gzip.open(tmp,'wt') as f:json.dump(data,f,separators=(',',':'),allow_nan=False)
        tmp.replace(path)
        print('restored',path,len(data['rows']))
if __name__=='__main__':restore()
