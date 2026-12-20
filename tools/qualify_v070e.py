#!/usr/bin/env python3
"""Consolidate prior A–C evidence and execute D external replay; never publish."""
import argparse, collections, importlib.metadata, json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from release_integrity import ROOT, verify, sha
from qualify_rts_v070c import check_python, comparison, SMOKE, run

KEYS=['rep','mode','policy','hour','code']
ERRORS=['voltage_error_pu','current_error_pu','slack_p_error_mw','slack_q_error_mvar']
PHASES={'a':('cigre_dispatch_qualification_external',1159,['stress_sample.csv','annual_sample.csv','episode_sample.csv']),
        'b':('cigre_chronological_external',127,['sample.csv']),
        'd':('cigre_capacity_external',305,['sample.csv'])}

def check_electrical(root, path, phase, historical=None):
    _,n,files=PHASES[phase]; path=Path(path)
    sources=[root/'results'/f'v070{phase}'/f for f in files]
    expected={f.name:sha(f) for f in sources}
    s=json.loads((path/'summary.json').read_text(encoding='utf-8')); csv=path/'comparison.csv'; d=pd.read_csv(csv)
    if s['source_sha256']!=expected or s['csv_sha256']!=sha(csv): raise ValueError(f'{phase}: evidence hashes')
    if (s['cases'],s['passed'],s['failed'],s['pandapower'])!=(n,n,0,'3.3.0') or len(d)!=n: raise ValueError(f'{phase}: evidence count/version')
    q=pd.concat([pd.read_csv(x,usecols=KEYS) for x in sources]); key=lambda x:collections.Counter(x[KEYS].itertuples(index=False,name=None))
    if key(q)!=key(d) or not d.status.eq('PASS').all() or not d.error.fillna('').eq('').all(): raise ValueError(f'{phase}: evidence coverage/status')
    if not d.electrical_violation.astype(str).str.lower().eq('false').all(): raise ValueError(f'{phase}: violation')
    e=d[ERRORS].to_numpy(float); limits=np.array([1e-6,1e-6,1e-5,1e-5])
    if not np.isfinite(e).all() or (e<0).any() or (e>=limits).any(): raise ValueError(f'{phase}: invalid numerical error')
    np.testing.assert_allclose(e.max(0),[s['maximum_errors'][k] for k in ERRORS],rtol=1e-12,atol=1e-20)
    if historical is not None:
        if s['csv_sha256']!=historical['csv_sha256'] or expected!=historical['source_sha256']: raise ValueError(f'{phase}: differs from previously reported raw evidence')
        np.testing.assert_allclose(e.max(0),historical['maxima'],rtol=1e-12,atol=1e-20)
    print(f'PASS: Phase {phase.upper()} {n} raw comparisons, source hashes and coverage.',flush=True)
    return s

def check_c(root,out,source,samples,pras_samples,stage):
    # Keep archived evidence immutable; recompute derived checks in a scratch copy.
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)/"review";shutil.copytree(out,work)
        check_python(root,work,source,samples)
        checks=comparison(work,samples,pras_samples)
        audit=out/"recomputed";audit.mkdir()
        for f in ("independent_exact_checks.csv","cross_software_qualified.csv"):shutil.copyfile(work/f,audit/f)
    ref=pd.read_csv(root/'results/v070e/pras_screen_reported.csv');ref=ref[ref.stage==stage]
    keys=['scale','mode','metric'];z=checks.merge(ref,on=keys,suffixes=('','_reported'),validate='one_to_one')
    if len(z)!=12 or len(ref)!=12: raise ValueError('Phase C coverage')
    for k in ['python','python_se','pras','pras_se','combined_z','rounded_exact_copper']:
        np.testing.assert_allclose(z[k],z[k+'_reported'],rtol=0,atol=5.1e-7,equal_nan=True)
    for k in ['cross_software_status','exact_reference_status']:
        if not z[k].eq(z[k+'_reported']).all(): raise ValueError(f'Phase C differs from reported {k}')
    print(f'PASS: Phase C {stage} raw records reproduce reported screen.',flush=True)
    return checks.cross_software_status.value_counts().to_dict()

def check_capacity(out,samples):
    keys=['scale','resource','case','model','load_shift_mw'];x=pd.read_csv(out/'exact.csv');c=pd.read_csv(out/'pras_cases.csv');j=pd.read_csv(out/'pras_capacity_results.csv');z=pd.read_csv(out/'capacity_comparison.csv')
    if len(x)!=12 or x.duplicated(['rounded','scale','kind']).any() or len(c)!=36 or len(j)!=36 or len(z)!=36: raise ValueError('D capacity coverage')
    for table in (j,z):
        if table.duplicated(keys).any() or not (table.samples==samples).all(): raise ValueError('D sample count / duplicate')
        m=c.merge(table,on=keys,suffixes=('_ref',''),validate='one_to_one')
        if len(m)!=36: raise ValueError('D key mismatch')
        for k in ('eue','lole'):
            np.testing.assert_allclose(m['exact_'+k],m['exact_'+k+'_ref'],rtol=1e-10,atol=1e-9)
            if not np.isfinite(m[[k,k+'_se']]).all().all() or (m[[k,k+'_se']]<0).any().any(): raise ValueError('Invalid PRAS metric')
    for k in ('eue','lole'):
        want=np.where(z[k+'_se']==0,'unresolved_zero_variance',np.where(abs(z[k]-z['exact_'+k])<=3*z[k+'_se'],'within_3se','investigate'))
        if not np.array_equal(want,z[k+'_status']): raise ValueError('Incorrect D screening')
    unique=z.drop_duplicates(['scale','model','load_shift_mw'])
    # Duplicated cases use the same PRAS cached estimate, not independent samples.
    for _,g in z.groupby(['scale','model','load_shift_mw']):
        if (g[['eue','eue_se','lole','lole_se']].nunique()!=1).any(): raise ValueError('Inconsistent cached risk')
    return {'rows':len(z),'unique_configurations':len(unique),'samples_per_configuration':samples,
            'eue_status':unique.eue_status.value_counts().to_dict(),'lole_status':unique.lole_status.value_counts().to_dict(),
            'interpretation':'risk-at-candidate screening; not independent PRAS root validation'}

def copy_new(src,dst):
    if not Path(src).is_dir(): raise FileNotFoundError(src)
    shutil.copytree(src,dst)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--prior-root',type=Path,required=True,help='Extracted Phase C GridTherm root with A/B external results, RTS source and PRAS env')
    a.add_argument('--initial-c',type=Path,required=True,help='Preserved 256/1024 RTS evidence')
    a.add_argument('--final-c',type=Path,help='Preserved 4096/4096 RTS evidence; default prior-root/external_benchmarks/rts_v070c')
    a.add_argument('--out',type=Path,required=True,help='New local evidence directory (must not exist)')
    a.add_argument('--pras-samples',type=int,default=1024)
    a.add_argument('--julia',default='julia');a.add_argument('--preflight',action='store_true');a.add_argument('--replay-ab',action='store_true')
    x=a.parse_args();root=ROOT;prior=x.prior_root.resolve();external=prior/'external_benchmarks';initial=x.initial_c.resolve();final=(x.final_c or external/'rts_v070c').resolve();out=x.out.resolve();source=external/'rts_source';project=external/'pras_env_v090'
    if x.pras_samples<2:a.error('Samples must be >=2')
    n=verify(root); print(f'PASS: {n} frozen release hashes.',flush=True)
    if out.exists():raise FileExistsError(f'Use a new evidence directory: {out}')
    for d in (initial,final,source,project,external/'cigre_v070a',external/'cigre_v070b'):
        if not d.is_dir():raise FileNotFoundError(d)
        if d==out or d in out.parents:raise ValueError('Evidence output must not be within a source directory')
    if initial==final:raise ValueError("Initial and final C evidence must be different directories")
    julia=shutil.which(x.julia)
    if not julia:raise RuntimeError('Julia executable not found')
    if not (project/'Project.toml').is_file() or not (project/'Manifest.toml').is_file():raise RuntimeError('PRAS environment not resolved')
    if importlib.metadata.version('pandapower')!='3.3.0':raise RuntimeError('pandapower 3.3.0 required')
    if x.preflight:print('PASS: prerequisites; raw evidence and execution not yet qualified.');return
    out.mkdir(parents=True);status={'phase':'v0.7.0-E','frozen_manifest_sha256':sha(root/'research/freeze_manifest_v070e.sha256'),'python':sys.version,'pras_samples_D':x.pras_samples,'state':'running','publication':'not performed'}
    def save():(out/'qualification_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    status['packages']={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','matplotlib','numba','llvmlite','pytest','pluggy','pandapower')}
    save();env=os.environ.copy();env.update(PYTHONPATH=str(root/'src'),PYTHONUTF8='1',MPLBACKEND='Agg')
    # Prior raw evidence copied first; no re-running or overwriting C by default.
    hist=json.loads((root/'research/v070abc_external_execution_report.json').read_text())
    try:
        run([sys.executable,'-m','pytest','-q'],root,env,out/'regression.log');status['regression']='passed';save()
        for phase in ('a','b'):
            dest=out/f'cigre_v070{phase}';copy_new(external/f'cigre_v070{phase}',dest)
            check_electrical(root,dest,phase,hist[phase.upper()]);status[phase.upper()]='reported raw evidence verified'
            if x.replay_ab:
                fresh=out/f'cigre_v070{phase}_replay';run([sys.executable,'-m','gridtherm.'+PHASES[phase][0],'--out',fresh],root,env,out/f'replay_{phase}.log');check_electrical(root,fresh,phase)
        for stage,src,ns,np_ in [('initial',initial,256,1024),('final',final,4096,4096)]:
            dest=out/f'RTS_C_{stage}';copy_new(src,dest);status['C_'+stage]=check_c(root,dest,source,ns,np_,stage)
        # Verify source files and original package versions, use only existing env.
        from gridtherm.rts_adequacy import acquire
        status['rts_sources']=acquire(source,False)
        notice=root/'research/notices/RTS-GMLC-data-use.md';shutil.copyfile(notice,out/'RTS-GMLC-data-use.md')
        if not (source/notice.name).exists():shutil.copyfile(notice,source/notice.name)
        for name in ('Project.toml','Manifest.toml'):shutil.copyfile(project/name,out/f'julia_{name}')
        smoke=out/'pras_deterministic_smoke.jl';smoke.write_text(SMOKE,encoding='utf-8');run([julia,f'--project={project}',smoke],root,env,out/'pras_smoke.log')
        dest=out/'cigre_v070d';run([sys.executable,'-m','gridtherm.cigre_capacity_external','--out',dest],root,env,out/'replay_d.log');status['D_electrical']=check_electrical(root,dest,'d');save()
        cap=out/'capacity_v070d';run([sys.executable,'-m','gridtherm.rts_capacity_qualification','--data-dir',source,'--output',cap],root,env,out/'capacity_python.log');status['D_exact']='passed';shutil.copyfile(notice,cap/notice.name);save()
        run([julia,f'--project={project}','-t','auto',root/'benchmarks/rts_gmlc/pras_capacity_compare.jl',cap,x.pras_samples],root,env,out/'capacity_pras.log')
        run([sys.executable,root/'benchmarks/rts_gmlc/compare_capacity_pras.py',cap],root,env,out/'capacity_comparison.log');status['D_capacity_screen']=check_capacity(cap,x.pras_samples)
        status['state']='execution_complete_review_required';print(json.dumps(status['D_capacity_screen'],indent=2),flush=True)
    except BaseException as ex:status['state']='incomplete';status['error']=str(ex);raise
    finally:
        status['frozen_hashes_after']=verify(root);save()
        # Keep raw data and personal logs local until owner review. Hash every evidence file.
        with (out/'evidence_manifest.sha256').open('w',encoding='utf-8',newline='\n') as f:
            for p in sorted(out.rglob('*')):
                if p.is_file() and p.name!='evidence_manifest.sha256':f.write(f'{sha(p)}  {p.relative_to(out).as_posix()}\n')
    print('Evidence:',out,flush=True)
if __name__=='__main__':main()
