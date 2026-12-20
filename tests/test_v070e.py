"""Consolidation/qualification safeguards. Synthetic fixtures, not external solver output."""
import importlib.util,sys,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import release_integrity as ri
import qualify_v070e as q

def test_previous_manifest_relocated():
    assert ri.verify(ROOT,'research/freeze_manifest_v070d.sha256',{'README.md':'research/frozen_v070d/README.md','pyproject.toml':'research/frozen_v070d/pyproject.toml'})==573

def test_manifest_rejects_tamper_and_path_escape(tmp_path):
    p=tmp_path/'a';p.write_bytes(b'actual');m=tmp_path/'manifest';m.write_text(f'{ri.sha(p)}  a\n');assert ri.verify(tmp_path,'manifest')==1
    p.write_bytes(b'tamper')
    with pytest.raises(ValueError):ri.verify(tmp_path,'manifest')
    m.write_text('a'*64+'  ../outside\n')
    with pytest.raises(ValueError):ri.verify(tmp_path,'manifest')

def test_claim_register_paths_and_ids():
    x=pd.read_csv(ROOT/'research/claim_register.csv');assert len(x)==23 and x.id.is_unique
    assert all((ROOT/s).is_file() for s in x.source)
    assert x.limitation.str.len().min()>10

def test_reported_c_initial_final_screen_not_equivalence():
    x=pd.read_csv(ROOT/'results/v070e/pras_screen_reported.csv');assert len(x)==24
    assert not x.duplicated(['stage','scale','mode','metric']).any()
    assert (x.evidence_class.str.startswith('user-reported')).all()
    assert x[x.stage=='initial'].cross_software_status.value_counts().to_dict()=={'within_3se':9,'unresolved_zero_variance':2,'investigate':1}
    assert x[x.stage=='final'].cross_software_status.eq('within_3se').all()
    assert x[x.stage=='final'].combined_z.abs().max()==pytest.approx(2.418875)

def fixture_electrical(tmp):
    out=tmp/'external';out.mkdir();src=ROOT/'results/v070d/sample.csv';d=pd.read_csv(src,usecols=q.KEYS);d['status']='PASS';d['error']='';d['electrical_violation']=False
    for k in q.ERRORS:d[k]=1e-10
    p=out/'comparison.csv';d.to_csv(p,index=False)
    s=dict(cases=len(d),passed=len(d),failed=0,pandapower='3.3.0',source_sha256={'sample.csv':ri.sha(src)},csv_sha256=ri.sha(p),maximum_errors={k:1e-10 for k in q.ERRORS})
    (out/'summary.json').write_text(json.dumps(s));return out,d,s

def test_electrical_audit_accepts_synthetic_fixture(tmp_path):
    out,d,s=fixture_electrical(tmp_path);assert q.check_electrical(ROOT,out,'d')['cases']==305

def test_electrical_audit_rejects_rehashed_bad_status(tmp_path):
    out,d,s=fixture_electrical(tmp_path);d.loc[0,'electrical_violation']=True;p=out/'comparison.csv';d.to_csv(p,index=False);s['csv_sha256']=ri.sha(p);(out/'summary.json').write_text(json.dumps(s))
    with pytest.raises(ValueError,match='violation'):q.check_electrical(ROOT,out,'d')

def test_electrical_audit_rejects_rehashed_bad_key(tmp_path):
    out,d,s=fixture_electrical(tmp_path);d.loc[0,'hour']=-1;p=out/'comparison.csv';d.to_csv(p,index=False);s['csv_sha256']=ri.sha(p);(out/'summary.json').write_text(json.dumps(s))
    with pytest.raises(ValueError,match='coverage'):q.check_electrical(ROOT,out,'d')

def test_capacity_screen_preserves_duplicates_and_failures(tmp_path):
    # Synthetic results with deliberately duplicated *configurations*, not labels.
    ex=pd.read_csv(ROOT/'results/v070d/rts_exact_connector.csv');ex.to_csv(tmp_path/'exact.csv',index=False)
    rows=[]
    for scale in (1.15,1.25):
        for kind in ('firm400','outage400','wind400'):
            for i,case in enumerate(('base','resource','efc_low','efc_high','elcc_low','elcc_high')):
                rows.append(dict(scale=scale,resource=kind,case=case,model='base' if i in (0,2,3) else kind,load_shift_mw=0 if i in (0,1) else i,exact_eue=12.,exact_lole=1.))
    c=pd.DataFrame(rows);c.to_csv(tmp_path/'pras_cases.csv',index=False);j=c.copy();j['samples']=1024;j['eue']=12.;j['eue_se']=1.;j['lole']=1.;j['lole_se']=.1
    j.loc[j.model=='wind400','eue']=16.;j.to_csv(tmp_path/'pras_capacity_results.csv',index=False);z=j.copy();z['eue_status']=np.where(z.model=='wind400','investigate','within_3se');z['lole_status']='within_3se';z.to_csv(tmp_path/'capacity_comparison.csv',index=False)
    d=q.check_capacity(tmp_path,1024);assert d['rows']==36 and d['unique_configurations']<36 and d['eue_status']['investigate']>0
    z.loc[z.model=='wind400','eue_status']='within_3se';z.to_csv(tmp_path/'capacity_comparison.csv',index=False)
    with pytest.raises(ValueError,match='screening'):q.check_capacity(tmp_path,1024)
