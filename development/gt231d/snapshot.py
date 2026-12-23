"""Freeze each exact milestone independently; never use unequal prefixes."""
from pathlib import Path
import gzip,json,time,sys
from restore_d import A,KEYS

def run(target):
    pending={Path('cache228')/f'annual_full_{s}_{m}.csv.checkpoint.json.gz' for s,m in KEYS}
    dest=A/'checkpoints';dest.mkdir(exist_ok=True)
    while pending:
        for p in list(pending):
            try:
                blob=p.read_bytes();data=json.loads(gzip.decompress(blob));n=len(data['rows'])
            except (OSError,EOFError,json.JSONDecodeError):continue
            if n<target:continue
            if n>target:raise ValueError(f'{p} passed exact boundary before capture: {n}')
            tmp=dest/(p.name+'.snapshot.tmp');tmp.write_bytes(blob);tmp.replace(dest/p.name);pending.remove(p)
            print('captured',p.name,n,flush=True)
        if pending:time.sleep(5)
    print('all six captured at',target,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
