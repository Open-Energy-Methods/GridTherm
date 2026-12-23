"""Reconstruct C without mutating A/B evidence or shortening live histories."""
from pathlib import Path
import sys,json,gzip,lzma
OUT=Path(__file__).resolve().parent
A=OUT.parent/'gt231'; B=OUT.parent/'gt231b'
sys.path[:0]=[str(B),str(A)]
from codec import digest,decode
from restore_b import reconstruct,select,validated,case_inputs,experiment_inputs
KEYS={(s,m) for s in (45901,45902,45903) for m in ('adaptive','refined')}

def apply_layer(bases,records,groups):
    if len(records)!=len(groups) or len(records)!=len(KEYS):raise ValueError('incomplete layer')
    out={}
    for r,tail in zip(records,groups):
        key=(r['seed'],r['mode'])
        if key in out or key not in KEYS:raise ValueError('duplicate or unexpected path')
        if r['end_hours']<=r['base_hours']:raise ValueError('non-increasing layer')
        out[key]=reconstruct(bases[key],tail,r)
    if set(out)!=KEYS:raise ValueError('missing path')
    return out

def load_b():
    bases={(s,m):json.loads(lzma.decompress((A/f'{s}_{m}.json.xz').read_bytes())) for s,m in KEYS}
    idx=json.loads((B/'index.json').read_text())
    return apply_layer(bases,idx['records'],decode((B/'suffix.bin.xz').read_bytes()))

def restore():
    idx=json.loads((OUT/'index.json').read_text())
    full=apply_layer(load_b(),idx['records'],decode((OUT/'suffix.bin.xz').read_bytes()))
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
