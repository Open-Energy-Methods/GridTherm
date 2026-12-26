#!/usr/bin/env python3
"""Verify publication overlay and recompute statistical screens; no downloads or Git writes."""
from pathlib import Path
import sys,json,tempfile,shutil
import numpy as np
import pandas as pd
from release_integrity import ROOT,verify,sha
sys.path.insert(0,str(ROOT/'src'))
from qualify_v070e import check_electrical,check_capacity
from qualify_rts_v070c import comparison

def main():
    if not __debug__:
        raise RuntimeError("Run the historical public evidence audit without Python optimization")
    n=verify(ROOT); assert n==608
    p=ROOT/'research/publication_v070'; out=ROOT/'external_benchmarks'
    manifest=p/'publication_manifest.sha256'
    if manifest.exists(): print('Publication manifest entries:',verify(ROOT,str(manifest.relative_to(ROOT))))
    inv=pd.read_csv(p/'evidence_inventory.csv',keep_default_na=False)
    assert len(inv)==81 and inv.original_relative_path.is_unique
    pub=inv[inv.disposition=='byte_exact_public']; assert len(pub)==35 and pub.public_relative_path.is_unique
    for row in pub.itertuples(): assert sha(ROOT/row.public_relative_path)==row.original_sha256
    hist=json.loads((ROOT/'research/v070abc_external_execution_report.json').read_text());result={}
    for phase in 'abd':result[phase]=check_electrical(ROOT,out/f'cigre_v070{phase}',phase,hist.get(phase.upper()))['cases']
    for stage,ns,jns,want in [('initial',256,1024,{'within_3se':9,'investigate':1,'unresolved_zero_variance':2}),('final',4096,4096,{'within_3se':12})]:
        src=out/f'rts_v070c_{stage}'
        for file in ('annual.csv','pras_matched_python.csv'):
            x=pd.read_csv(src/file);assert len(x)==3*ns and not x.duplicated(['scale','replicate']).any() and set(x.scale)=={1.,1.15,1.25}
            assert all(set(g.replicate)==set(range(ns)) for _,g in x.groupby('scale'))
            for k in ('eue','lole'):
                v=x[[f'{m}_{k}' for m in ['copper','network','isolated']]].to_numpy();assert np.isfinite(v).all() and (v>=0).all() and (np.diff(v,axis=1)>=-1e-8).all()
        with tempfile.TemporaryDirectory() as td:
            t=Path(td)
            for f in ('pras_results.csv','pras_matched_python.csv','independent_exact_checks.csv'):shutil.copyfile(src/f,t/f)
            z=comparison(t,ns,jns);pd.testing.assert_frame_equal(z,pd.read_csv(src/'cross_software_qualified.csv'),check_dtype=False,rtol=1e-10,atol=1e-10)
        assert z.cross_software_status.value_counts().to_dict()==want;result['C_'+stage]=want
    cap=out/'capacity_v070d';d=check_capacity(cap,1024);assert d['eue_status']==d['lole_status']=={'within_3se':28}
    j=pd.read_csv(cap/'pras_capacity_results.csv');z=pd.read_csv(cap/'capacity_comparison.csv');m=j.merge(z,on=['scale','resource','case','model','load_shift_mw'],suffixes=('','_comparison'),validate='one_to_one');assert len(m)==36
    for k in ('samples','eue','eue_se','lole','lole_se','exact_eue','exact_lole'):np.testing.assert_allclose(m[k],m[k+'_comparison'],rtol=1e-12,atol=1e-10)
    f=pd.read_csv(ROOT/'results/v070d/rts_exact_connector.csv');m=pd.read_csv(cap/'exact.csv').merge(f,on=['rounded','scale','kind'],suffixes=('','_ref'),validate='one_to_one');assert len(m)==12
    for k in ('base_eue','base_lole','resource_eue','resource_lole','efc_mw','elcc_mw'):np.testing.assert_allclose(m[k],m[k+'_ref'],rtol=1e-8,atol=1e-7)
    for k in ('eue','lole'):np.testing.assert_allclose(z[k+'_z'],(z[k]-z['exact_'+k])/z[k+'_se'],rtol=1e-10,atol=1e-10)
    result['D']=d;print('PASS: public evidence audit (not a new solver execution)');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
