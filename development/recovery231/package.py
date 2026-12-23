"""Archive recovery branch independent of the lost A/C/D raw payloads."""
from pathlib import Path
import sys,gzip,json,zipfile,hashlib
from recover import OUT,SEEDS,MODES,name,encode,decode,digest
ROOT=OUT.parents[1]

def build(target,dest):
    groups=[];records=[]
    for seed in SEEDS:
        for mode in MODES:
            obj=json.loads(gzip.decompress((OUT/f'snapshot_{target}'/name(seed,mode)).read_bytes()));assert len(obj['rows'])==target
            records.append(dict(seed=seed,mode=mode,hours=target,sha256=digest(obj['rows'])));groups.append(obj)
    payload=encode(groups);assert decode(payload)==groups
    p=OUT/'recovery_payload.bin.xz';p.write_bytes(payload)
    i=OUT/'recovery_index.json';i.write_text(json.dumps(dict(recovery_branch=True,original_checkpoint_hashes_not_recreated=True,records=records),indent=2)+'\n')
    files=[p,i,OUT/'recover.py',OUT/'restore_recovered.py',OUT/'audit_recovery.py',OUT/'package.py',OUT/'README.md',OUT/'tests.txt',OUT/'recovery_tests.txt',ROOT/'tests/test_recovery231.py',ROOT/'development/gt231/restore_panel.py']
    if (OUT/'stitch_validation.csv').exists():files.append(OUT/'stitch_validation.csv')
    files.extend(f for f in (OUT/f'audit_{target}').rglob('*') if f.is_file())
    manifest=OUT/'files.sha256';manifest.write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n' for f in sorted(files)))
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in files+[manifest]:z.write(f,f.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(str(f.relative_to(ROOT)))==f.read_bytes() for f in files+[manifest])
    print('archive',dest,Path(dest).stat().st_size,'manifest',len(files),'payload',len(payload),flush=True)
if __name__=='__main__':build(int(sys.argv[1]),sys.argv[2])
