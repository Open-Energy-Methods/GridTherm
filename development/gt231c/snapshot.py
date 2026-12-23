"""Freeze a common milestone, ignoring transient partial reads."""
from pathlib import Path
import gzip,json,time,sys
from restore_c import A,KEYS

def run(target):
    paths=[Path('cache228')/f'annual_full_{s}_{m}.csv.checkpoint.json.gz' for s,m in sorted(KEYS)]
    dest=A/'checkpoints';dest.mkdir(exist_ok=True)
    while True:
        try:
            blobs=[p.read_bytes() for p in paths]; lengths=[len(json.loads(gzip.decompress(b))['rows']) for b in blobs]
        except (OSError,EOFError,json.JSONDecodeError):
            time.sleep(3);continue
        if min(lengths)>=target:
            if len(set(lengths))!=1 or lengths[0]!=target:raise ValueError(f'unexpected checkpoint boundaries {lengths}')
            for path,blob in zip(paths,blobs):
                tmp=dest/(path.name+'.snapshot.tmp');tmp.write_bytes(blob);tmp.replace(dest/path.name)
            print('captured',lengths,flush=True);return
        time.sleep(5)
if __name__=='__main__':run(int(sys.argv[1]))
