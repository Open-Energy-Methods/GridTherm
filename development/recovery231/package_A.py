"""Persist just the newly regenerated A prefix; the saved B archive is required."""
from pathlib import Path
import sys,json,gzip,zipfile,hashlib
from recover import OUT,SEEDS,MODES,name,encode,decode,digest,write,stitch
ROOT=OUT.parents[1]

def build(dest):
    groups=[];records=[]
    for seed in SEEDS:
        for mode in MODES:
            data=json.loads(gzip.decompress((OUT/'A_replay'/name(seed,mode)).read_bytes()));assert len(data['rows'])==1008;groups.append(data);records.append(dict(seed=seed,mode=mode,sha256=digest(data['rows'])))
    p=OUT/'A_replay.bin.xz';payload=encode(groups);assert decode(payload)==groups;p.write_bytes(payload)
    i=OUT/'A_replay_index.json';i.write_text(json.dumps(dict(records=records,required_B_archive='GridTherm_GT231B_panel_continuation.zip',required_B_sha256='25be7de09641417a5004f90f4435b1077d2bd93f8a8c49b785d2f918eb2c65df'),indent=2)+'\n')
    fs=[p,i,OUT/'recover.py',OUT/'package_A.py',OUT/'audit_recovery.py',OUT/'restore_recovered.py',OUT/'package.py',OUT/'README.md',OUT/'stitch_validation.csv',OUT/'tests.txt',OUT/'recovery_tests.txt',ROOT/'tests/test_recovery231.py',ROOT/'development/gt231/restore_panel.py']
    fs.extend(f for f in (OUT/'audit_2016').rglob('*') if f.is_file())
    m=OUT/'A_replay_manifest.sha256';m.write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n' for f in sorted(fs)))
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in fs+[m]:z.write(f,f.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(str(f.relative_to(ROOT)))==f.read_bytes() for f in fs+[m])
    print('A replay patch',dest,Path(dest).stat().st_size,'manifest',len(fs))

def load(archive):
    idx=json.loads((OUT/'A_replay_index.json').read_text());g=decode((OUT/'A_replay.bin.xz').read_bytes());assert len(g)==len(idx['records'])==6
    (OUT/'A_replay').mkdir(exist_ok=True)
    for r,data in zip(idx['records'],g):
        assert len(data['rows'])==1008 and digest(data['rows'])==r['sha256'];write(OUT/'A_replay'/name(r['seed'],r['mode']),data)
    stitch(archive)
if __name__=='__main__':
    if sys.argv[1]=='build':build(sys.argv[2])
    elif sys.argv[1]=='load':load(sys.argv[2])
