"""Lossless incremental supplements of the NEW recovery branch."""
from pathlib import Path
import sys,json,gzip,zipfile,hashlib
from recover import OUT,SEEDS,MODES,name,encode,decode,digest,write,compare_rows
ROOT=OUT.parents[1]

def build(start,end,dest):
    if end==9480:
        import pandas as pd,numpy as np
        a=pd.read_csv(OUT/'audit_9480'/'panel_summary.csv').sort_values(['seed','mode']).reset_index(drop=True)
        b=pd.read_csv(OUT/'audit_9480'/'annual_energy_ledger.csv');b=b[b.period=='scored'].sort_values(['seed','mode']).reset_index(drop=True)
        assert len(a)==len(b)==12 and a[['seed','mode']].equals(b[['seed','mode']])
        for x,y in [('ens','ENS_MWh'),('start_soc','start_SOC_MWh'),('end_soc','end_SOC_MWh'),('charge_MWh','charge_MWh'),('battery_discharge_MWh','discharge_MWh')]:
            np.testing.assert_allclose(a[x],b[y],rtol=0,atol=1e-7)
        assert b.SOC_balance_residual_MWh.abs().max()<1e-7
    groups=[];records=[]
    for seed in SEEDS:
        for mode in MODES:
            a=json.loads(gzip.decompress((OUT/f'snapshot_{start}'/name(seed,mode)).read_bytes()));b=json.loads(gzip.decompress((OUT/f'snapshot_{end}'/name(seed,mode)).read_bytes()));assert len(a['rows'])==start and len(b['rows'])==end
            assert a['fingerprint']==b['fingerprint'] and digest(a['rows'])==digest(b['rows'][:start])
            groups.append(dict(fingerprint=b['fingerprint'],rows=b['rows'][start:]));records.append(dict(seed=seed,mode=mode,base_hours=start,end_hours=end,base_sha256=digest(a['rows']),full_sha256=digest(b['rows'])))
    payload=encode(groups);assert decode(payload)==groups
    p=OUT/f'suffix_{start}_{end}.bin.xz';p.write_bytes(payload)
    i=OUT/f'index_{start}_{end}.json';i.write_text(json.dumps(dict(records=records,recovery_branch=True),indent=2)+'\n')
    fs=[p,i,OUT/'package_suffix.py',OUT/'recover.py',OUT/'audit_recovery.py',OUT/'thermal_exposure.py',OUT/'README.md',OUT/'tests.txt',OUT/'recovery_tests.txt',ROOT/'tests'/'test_recovery231_contingencies.py',OUT/'contingency_tests.txt']
    if end==9480:fs.append(OUT/'annual_ledger.py')
    fs.extend(f for f in (OUT/f'audit_{end}').rglob('*') if f.is_file())
    m=OUT/f'files_{start}_{end}.sha256';m.write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n' for f in sorted(fs)))
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in fs+[m]:z.write(f,f.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None and all(z.read(str(f.relative_to(ROOT)))==f.read_bytes() for f in fs+[m])
    print('recovery suffix',start,end,Path(dest).stat().st_size,'manifest',len(fs))

def restore(start,end):
    from resume import validated
    from audit import case_inputs,experiment_inputs
    records=json.loads((OUT/f'index_{start}_{end}.json').read_text())['records'];groups=decode((OUT/f'suffix_{start}_{end}.bin.xz').read_bytes());assert len(records)==len(groups)==6
    plans=[]
    for r,tail in zip(records,groups):
        s,m=r['seed'],r['mode'];p=Path('cache228')/name(s,m);inp=case_inputs('annual','full',s);sensor=experiment_inputs(s,'stress' if s%2==0 else 'sampled',len(inp[3]),inp[-1]);base=validated(p,('annual','full',s,m),inp,sensor)
        assert len(base['rows'])>=start and digest(base['rows'][:start])==r['base_sha256'] and base['fingerprint']==tail['fingerprint']
        full=dict(fingerprint=base['fingerprint'],rows=base['rows'][:start]+tail['rows']);assert len(full['rows'])==end and digest(full['rows'])==r['full_sha256']
        n=min(len(base['rows']),end);assert digest(base['rows'][:n])==digest(full['rows'][:n])
        if len(base['rows'])<end:plans.append((p,full))
    for p,full in plans:write(p,full);print('restored',p,len(full['rows']))
if __name__=='__main__':
    a,b=map(int,sys.argv[2:4]);assert a<b
    if sys.argv[1]=='build':build(a,b,sys.argv[4])
    elif sys.argv[1]=='restore':restore(a,b)
