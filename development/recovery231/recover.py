"""Rebuild missing A by frozen replay, then validate surviving B before reuse.
This creates a NEW provenance branch, never claims the lost archive digest.
"""
from pathlib import Path
import sys,json,gzip,hashlib,time
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;DEV=OUT.parent;B=DEV/'gt231b'
sys.path[:0]=[str(B),str(DEV/'gt229'),str(DEV/'gt228')]
from codec import decode,digest,encode
from audit import case_inputs,experiment_inputs,fingerprint
from gridtherm.cigre_gt228 import replay_mpc
from resume import validated
SEEDS=(45901,45902,45903);MODES=('adaptive','refined')

def name(seed,mode):return f'annual_full_{seed}_{mode}.csv.checkpoint.json.gz'
def capture(target,dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    pending={(s,m) for s in SEEDS for m in MODES}
    while pending:
        for s,m in sorted(pending):
            p=Path('cache228')/name(s,m)
            try:data=json.loads(gzip.decompress(p.read_bytes()))
            except (OSError,EOFError,json.JSONDecodeError):continue
            if len(data['rows'])<target:continue
            # A later checkpoint may legitimately contain the exact earlier rows.
            data['rows']=data['rows'][:target]
            write(dest/name(s,m),data);pending.remove((s,m));print('capture',s,m,target,flush=True)
        if pending:time.sleep(5)

def write(path,data):
    tmp=path.with_suffix('.recovery.tmp')
    with gzip.open(tmp,'wt') as f:json.dump(data,f,allow_nan=False,separators=(',',':'))
    tmp.replace(path)

def compare_rows(a,b):
    assert len(a)==len(b);delta=0.
    for x,y in zip(a,b):
        assert set(x)==set(y)
        for key,v in x.items():
            if key=='seconds':continue
            w=y[key]
            if isinstance(v,(int,float)) and not isinstance(v,bool):delta=max(delta,abs(v-w))
            else:assert v==w,(key,v,w)
    if delta>=1e-8:raise ValueError(f'boundary mismatch: {delta}')
    return delta

def stitch(archive=None):
    import zipfile
    arc=Path(archive) if archive else OUT.parents[2]/'recovered'/'Power Systems Engineering'/'GridTherm_GT231B_panel_continuation.zip'
    assert hashlib.sha256(arc.read_bytes()).hexdigest()=='25be7de09641417a5004f90f4435b1077d2bd93f8a8c49b785d2f918eb2c65df'
    with zipfile.ZipFile(arc) as z:
        assert z.testzip() is None
        for f in ('index.json','suffix.bin.xz'):
            assert (B/f).read_bytes()==z.read('development/gt231b/'+f)
    idx=json.loads((B/'index.json').read_text()); groups=decode((B/'suffix.bin.xz').read_bytes())
    assert len(groups)==len(idx['records'])==6
    plans=[];report=[]
    for r,tail in zip(idx['records'],groups):
        s,m=r['seed'],r['mode'];inp=case_inputs('annual','full',s);d,g,t,a,c,warm=inp
        sensor=experiment_inputs(s,'stress' if s%2==0 else 'sampled',len(a),warm)
        base=validated(OUT/'A_replay'/name(s,m),('annual','full',s,m),inp,sensor)
        assert base['fingerprint']==tail['fingerprint'] and len(base['rows'])==r['base_hours']==1008
        # Re-solve the first twelve surviving B hours from the regenerated A.
        stop=1008+12+2
        replay=replay_mpc(d[:stop],g[:stop],t[:stop],a[:stop],sensor,m,warm=warm,prefix=base['rows'])
        err=compare_rows(tail['rows'][:12],replay[1008:1020])
        full=dict(fingerprint=base['fingerprint'],rows=base['rows']+tail['rows'])
        assert len(full['rows'])==2016 and all(q['h']==i and q['mode']==m for i,q in enumerate(full['rows']))
        old=pd.read_csv(B/str(s)/'paired_hourly.csv.gz')[m].to_numpy();new=np.array([q['ens'] for q in full['rows'] if q['score']]);np.testing.assert_allclose(new,old,rtol=0,atol=1e-8)
        report.append(dict(seed=s,mode=m,regenerated_hours=1008,reused_hours=1008,boundary_max_numeric_difference=err,paired_ENS_max_difference=float(np.max(abs(new-old))),regenerated_prefix_sha256=digest(base['rows']),original_prefix_sha256=r['base_digest'],new_full_sha256=digest(full['rows']),original_full_sha256=r['full_digest']))
        plans.append((Path('cache228')/name(s,m),full))
    # All checks pass before changing any live checkpoint. Never overwrite an
    # already longer live record unless the physical overlap agrees.
    for path,full in plans:
        if path.exists():
            old=json.loads(gzip.decompress(path.read_bytes()));compare_rows(old['rows'][:min(len(old['rows']),2016)],full['rows'][:min(len(old['rows']),2016)])
            if len(old['rows'])>2016:continue
        write(path,full)
    pd.DataFrame(report).to_csv(OUT/'stitch_validation.csv',index=False)
    print(pd.DataFrame(report).drop(columns=['regenerated_prefix_sha256','original_prefix_sha256','new_full_sha256','original_full_sha256']).to_string(index=False),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='capture':capture(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=='stitch':stitch(*sys.argv[2:])
