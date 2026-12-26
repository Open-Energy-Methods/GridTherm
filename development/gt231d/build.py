"""Verify A/B/C prerequisites, audit D, write compact suffix and immutable manifest."""
from pathlib import Path
import sys,json,gzip,zipfile,hashlib,io
import pandas as pd
from restore_d import OUT,A,B,C,KEYS,load_c,apply_layer,digest
from strata import analyze as stratify
from codec import encode,decode
from interval import compare as interval_compare
from tradeoff import compare as tradeoff
ROOT=OUT.parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(dest):
    za=ROOT.parent/'GridTherm_GT231A_panel_checkpoint.zip';zb=ROOT.parent/'GridTherm_GT231B_panel_continuation.zip'
    zc=ROOT.parent/'GridTherm_GT231C_panel_continuation.zip'
    assert sha(zc)=='ec3c4625b477795f7a229ad4d85598166e7bbf040cac0fbfb3c424f6727a5959'
    assert sha(za)=='88bfe9e945f3ca3283be2ca737ba67d0a7818609d125dc3b47576fd66e1a326f'
    assert sha(zb)=='25be7de09641417a5004f90f4435b1077d2bd93f8a8c49b785d2f918eb2c65df'
    for arc,root,count in (('GridTherm_v0.7.0-final.zip',ROOT.parent,669),('GridTherm_GT228_cumulative.zip',ROOT,115)):
        with zipfile.ZipFile(ROOT.parent/arc) as z:
            names=[n for n in z.namelist() if not n.endswith('/')]
            assert len(names)==count and all((root/n).read_bytes()==z.read(n) for n in names)
    with zipfile.ZipFile(za) as z:
        for seed,mode in KEYS:assert (A/f'{seed}_{mode}.json.xz').read_bytes()==z.read(f'development/gt231/{seed}_{mode}.json.xz')
    with zipfile.ZipFile(zb) as z:
        assert z.testzip() is None
        for f in ('index.json','suffix.bin.xz'):assert (B/f).read_bytes()==z.read(f'development/gt231b/{f}')
        for line in z.read('development/gt231b/files.sha256').decode().splitlines():
            h,p=line.split('  ',1);assert hashlib.sha256(z.read(p)).hexdigest()==h and (ROOT/p).read_bytes()==z.read(p)
    with zipfile.ZipFile(zc) as z:
        assert z.testzip() is None
        for line in z.read('development/gt231c/files.sha256').decode().splitlines():
            h,p=line.split('  ',1);assert hashlib.sha256(z.read(p)).hexdigest()==h and (ROOT/p).read_bytes()==z.read(p)
        bases=load_c();records=[];groups=[];fulls={};inc=[];trade=[];strata=[]
        summary=pd.read_csv(A/'panel_summary.csv');gate=json.loads((A/'gate.json').read_text())
        assert len(summary)==12 and gate['completed_paths']==1 and gate['annual_panel']=='INCOMPLETE'
        for seed in sorted({s for s,m in KEYS}):
            assert gate['seed_chronological_hours'][str(seed)]==4032
            rv=pd.read_csv(A/str(seed)/'resume_validation.csv')
            assert len(rv)==2 and rv.max_numeric_difference.lt(1e-8).all()
            prev=pd.read_csv(io.BytesIO(z.read(f'development/gt231c/{seed}/paired_hourly.csv.gz')),compression='gzip')
            curr=pd.read_csv(A/str(seed)/'paired_hourly.csv.gz')
            inc.extend(dict(seed=seed,**r) for r in interval_compare(prev,curr))
            trade.extend(tradeoff(curr,seed,'cumulative'))
            trade.extend(tradeoff(curr.iloc[len(prev):],seed,'new_interval',len(prev)))
            assert len(prev)==2304 and len(curr)==3312
            strata.extend(stratify(seed,curr,len(prev)))
            for mode in ('adaptive','refined'):
                base=bases[(seed,mode)];k=len(base['rows'])
                name=f'annual_full_{seed}_{mode}.csv.checkpoint.json.gz'
                full=json.loads(gzip.decompress((A/'checkpoints'/name).read_bytes()));end=len(full['rows'])
                assert k==3024 and end==4032 and end==int(rv[rv['mode']==mode].checkpoint_length.iloc[0])
                assert base['fingerprint']==full['fingerprint'] and digest(base['rows'])==digest(full['rows'][:k])
                records.append(dict(seed=seed,mode=mode,base_hours=k,end_hours=end,base_digest=digest(base['rows']),full_digest=digest(full['rows'])))
                groups.append(dict(fingerprint=full['fingerprint'],rows=full['rows'][k:]));fulls[(seed,mode)]=full
    payload=encode(groups);assert apply_layer(bases,records,decode(payload))==fulls
    (OUT/'suffix.bin.xz').write_bytes(payload)
    (OUT/'index.json').write_text(json.dumps(dict(base_archive=zc.name,base_sha256=sha(zc),ancestors={za.name:sha(za),zb.name:sha(zb)},records=records),indent=2)+'\n')
    for name in ('panel_summary.csv','paired_seed_differences.csv','input_coverage.csv','gate.json'):(OUT/name).write_bytes((A/name).read_bytes())
    pd.DataFrame(inc).to_csv(OUT/'incremental_interval.csv',index=False)
    pd.DataFrame(trade).to_csv(OUT/'policy_tradeoff.csv',index=False)
    pd.DataFrame(strata).to_csv(OUT/'stratified_reliability.csv',index=False)
    for seed in (45901,45902,45903):
        target=OUT/str(seed);target.mkdir(exist_ok=True)
        for p in (A/str(seed)).glob('*.csv*'):(target/p.name).write_bytes(p.read_bytes())
    assert '332 passed' in (OUT/'tests.txt').read_text()
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!='files.sha256']
    for seed in (45901,45902,45903):files+=sorted((OUT/str(seed)).glob('*.csv*'))
    files.append(ROOT/'tests/test_gt231d.py');manifest=OUT/'files.sha256'
    manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT)}\n' for p in sorted(files)))
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files+[manifest]):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and all(z.read(str(p.relative_to(ROOT)))==p.read_bytes() for p in files+[manifest])
    print('verified exact six reconstructed paths',len(files),dest,dest.stat().st_size,'payload',len(payload))
if __name__=='__main__':build(Path(sys.argv[1]).resolve())
