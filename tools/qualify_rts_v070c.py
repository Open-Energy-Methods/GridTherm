#!/usr/bin/env python3
"""Local qualification runner for frozen GridTherm v0.7.0-C (no Git writes).
Python 3.10+; use the existing GridTherm virtual environment.
Julia >=1.10 and PRAS 0.9.0 are required for the PRAS portion.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ZIP_HASH = '8fd8c0d39d3cc965b1dd31b04a14758dc663eff6fcf42c9954062e82f0f3c731'
MANIFEST = 'research/freeze_manifest_v070c.sha256'
# Additional independent full-profile analytical references computed in the connector.
# Unrounded values use FOR directly and the integrated-CDF recurrence; rounded values
# are diagnostic only because decimal parsing can change floating half-MW ties.
REFERENCE = [
 (1.0, .23380931940088662, .001898082129418128, 2108.365128410024, 16.821585225523872),
 (1.15, 320.74746288749424, 1.779779116133431, 30311.08004857887, 173.14498364124194),
 (1.25, 9370.837430253978, 35.44156643765274, 119368.1825147472, 463.5612134976688),
]
SCALES = (1., 1.15, 1.25)
PRAS_PACKAGES = ('PRAS', 'PRASCore', 'PRASFiles', 'PRASCapacityCredits')
PRAS_VERSION = '0.9.0'


def sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def verify(root):
    rows = (root/MANIFEST).read_text(encoding='utf-8').splitlines()
    if len(rows) != 541:
        raise ValueError(f'Expected 541 manifest entries, got {len(rows)}')
    names = set()
    for row in rows:
        h, name = row.split('  ', 1)
        target = (root/name).resolve()
        if root.resolve() not in target.parents or name in names:
            raise ValueError(f'Invalid manifest path: {name}')
        names.add(name)
        if sha(target) != h:
            raise ValueError(f'Frozen file mismatch: {name}')
    print('PASS: 541 frozen file hashes.', flush=True)


def run(cmd, root, env, log):
    print('\nRUN:', subprocess.list2cmdline([str(x) for x in cmd]), flush=True)
    with log.open('w', encoding='utf-8') as f:
        proc = subprocess.Popen([str(x) for x in cmd], cwd=root, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in proc.stdout:
            print(line, end='', flush=True)
            f.write(line); f.flush()
        code = proc.wait()
    if code:
        raise RuntimeError(f'Command failed ({code}); see {log}')


def exact_isolated(load, renew, units, copt):
    import numpy as np
    e = 0.; log_no_shortage = np.zeros(len(load))
    # Product of three regional non-shortage probabilities; stable for small LOLP.
    for a in range(3):
        p = copt(units[units[:, 0] == a])
        d = load[:, a] - renew[:, a]
        k = np.ceil(d).astype(int)-1
        idx = np.clip(k, 0, len(p)-1)
        # Compute positive shortfall by integrating cumulative probability rather than
        # subtracting two nearly equal first moments.
        f = np.cumsum(p)
        integral = np.r_[0., np.cumsum(f[:-1])]
        floor = np.floor(np.maximum(d, 0.)).astype(int)
        frac = np.maximum(d, 0.)-floor
        m = np.minimum(floor, len(p)-1)
        e += float((integral[m] + (np.maximum(floor-(len(p)-1),0)+frac)*f[m]).sum())
        h = np.where(k<0, 0., np.clip(f[idx],0,1))
        with np.errstate(divide='ignore'):
            log_no_shortage += np.log1p(-h)
    return e, float(-np.expm1(log_no_shortage).sum())


def check_python(root, out, source, samples):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(root/'src'))
    from gridtherm import rts_adequacy as rts
    hashes = rts.acquire(source)
    l,r,u,t,*_ = rts.load_model(source)
    result = json.loads((out/'audit.json').read_text(encoding='utf-8'))
    if result['sources'] != hashes or result['samples'] != samples or result['hours'] != 8784:
        raise ValueError('Python audit metadata does not match pinned inputs')
    rows = []
    for scale,ce,ch,ie,ih in REFERENCE:
        e,h = rts.exact_copper(l*scale,r,u)
        iso_e,iso_h = exact_isolated(l*scale,r,u,rts.copt)
        if not np.allclose([e,h,iso_e,iso_h],[ce,ch,ie,ih],rtol=1e-8,atol=1e-8):
            raise ValueError(f'Unrounded exact reference mismatch at {scale}: {e,h,iso_e,iso_h}')
        rounded = np.loadtxt(out/'exchange'/f'rounded_{round(scale*100)}.csv',delimiter=',',skiprows=1)
        if rounded.shape != (8784,6) or not np.array_equal(rounded,np.c_[np.rint(l*scale),np.rint(r)]):
            raise ValueError(f'Rounded exchange mismatch at {scale}')
        re,rh = rts.exact_copper(rounded[:,:3],rounded[:,3:],u)
        rie,rih = exact_isolated(rounded[:,:3],rounded[:,3:],u,rts.copt)
        rows.append(dict(scale=scale,unrounded_copper_eue=e,unrounded_copper_lole=h,
                         unrounded_isolated_eue=iso_e,unrounded_isolated_lole=iso_h,
                         rounded_copper_eue=re,rounded_copper_lole=rh,
                         rounded_isolated_eue=rie,rounded_isolated_lole=rih))
    pd.DataFrame(rows).to_csv(out/'independent_exact_checks.csv',index=False)
    for file in ('annual.csv','pras_matched_python.csv'):
        d = pd.read_csv(out/file)
        if len(d)!=3*samples or set(d.scale)!=set(SCALES) or d.duplicated(['scale','replicate']).any():
            raise ValueError(f'Incomplete annual coverage: {file}')
        for scale in SCALES:
            z=d[d.scale==scale]
            if set(z.replicate)!=set(range(samples)):
                raise ValueError(f'Incomplete annual replicates: {file} {scale}')
            for k in ('eue','lole'):
                x=z[[f'{m}_{k}' for m in ('copper','network','isolated')]].to_numpy()
                if not np.isfinite(x).all() or (x<-1e-8).any() or (np.diff(x,axis=1)<-1e-8).any():
                    raise ValueError(f'Invalid nested reliability bounds: {file}')
    print('PASS: pinned source hashes, full-year exact references, rounded exchange and annual coverage.',flush=True)


def comparison(out, py_samples, pras_samples):
    import numpy as np
    import pandas as pd
    j=pd.read_csv(out/'pras_results.csv')
    p=pd.read_csv(out/'pras_matched_python.csv')
    e=pd.read_csv(out/'independent_exact_checks.csv').set_index('scale')
    expected={(s,m) for s in SCALES for m in ('copper','network')}
    if len(j)!=6 or set(zip(j.scale,j['mode']))!=expected or not (j.samples==pras_samples).all():
        raise ValueError('PRAS result coverage or sample count mismatch')
    nums=j[['eue','lole','eue_se','lole_se']].to_numpy(float)
    if not np.isfinite(nums).all() or (nums<0).any(): raise ValueError('Invalid PRAS metrics')
    def screen(estimate,reference,se):
        if se==0:
            return 'unresolved_zero_variance' if estimate==0 and reference==0 else ('exact_agreement_zero_variance' if estimate==reference else 'investigate_zero_variance')
        return 'within_3se' if abs(estimate-reference)<=3*se else 'investigate'
    rows=[]
    for _,row in j.iterrows():
        s,mode=float(row.scale),row['mode']; z=p[p.scale==s]
        if len(z)!=py_samples: raise ValueError('Python sample count mismatch')
        for k in ('eue','lole'):
            x=z[f'{mode}_{k}']; py=float(x.mean()); pse=float(x.sem()); jm=float(row[k]); js=float(row[k+'_se'])
            se=math.hypot(pse,js); ref=float(e.loc[s,f'rounded_copper_{k}']) if mode=='copper' else None
            status=screen(jm,py,se)
            if mode=='copper' and (pse==0 and py==0 and ref>0 or js==0 and jm==0 and ref>0):
                # No observed events does not imply a positive expected risk is zero.
                exact_status='unresolved_rare_event'
            elif mode=='copper':
                exact_status=screen(py,ref,pse)+' / '+screen(jm,ref,js)
            else: exact_status='no_exact_network_reference'
            rows.append(dict(scale=s,mode=mode,metric=k,python=py,python_se=pse,pras=jm,pras_se=js,
                             combined_z=(jm-py)/se if se else np.nan,rounded_exact_copper=ref,
                             cross_software_status=status,exact_reference_status=exact_status))
    d=pd.DataFrame(rows);d.to_csv(out/'cross_software_qualified.csv',index=False)
    print(d.to_string(index=False),flush=True)
    return d


SMOKE = r'''using PRAS, Dates, Pkg
for name in ("PRAS", "PRASCore", "PRASFiles", "PRASCapacityCredits")
    p = only(filter(x -> x.second.name == name, collect(Pkg.dependencies()))).second
    @assert p.version == v"0.9.0" "Unexpected PRAS component version"
end
# Deterministic two-area toy system. A supplies 10 MW, B needs 8 MW, tie allows 5 MW.
# Each of four hours has a 3 MW shortage with the tie, and zero in copperplate.
N=4; L=1; T=Hour; P=MW; E=MWh
stamp=DateTime(2020,1,1):Hour(1):DateTime(2020,1,1,3)
gens=Generators{N,L,T,P}(["G"],["fixed"],fill(10,1,N),zeros(1,N),ones(1,N))
stores=Storages{N,L,T,P,E}(); hybrids=GeneratorStorages{N,L,T,P,E}()
regions=Regions{N,P}(["A","B"],vcat(zeros(Int,1,N),fill(8,1,N)))
interfaces=Interfaces{N,P}([1],[2],fill(5,1,N),fill(5,1,N))
lines=Lines{N,L,T,P}(["tie"],["fixed"],fill(5,1,N),fill(5,1,N),zeros(1,N),ones(1,N))
network=SystemModel(regions,interfaces,gens,[1:1,2:1],stores,[1:0,1:0],hybrids,[1:0,1:0],lines,[1:1],stamp)
copper=SystemModel(gens,stores,hybrids,stamp,fill(8,N))
for (sys,expected_eue,expected_lole) in ((network,12.,4.),(copper,0.,0.))
    sf,=assess(sys,SequentialMonteCarlo(samples=4,seed=1,threaded=false),Shortfall())
    @assert isapprox(val(EUE(sf)),expected_eue; atol=1e-10)
    @assert isapprox(val(LOLE(sf)),expected_lole; atol=1e-10)
    @assert stderror(EUE(sf))==0.0 && stderror(LOLE(sf))==0.0
end
println("PASS: deterministic PRAS transport and copperplate smoke cases.")
println("Julia ",VERSION,"; PRAS ",Base.pkgversion(PRAS)); Pkg.status()
'''


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('archive',type=Path);a.add_argument('--root',type=Path)
    a.add_argument('--samples',type=int,default=256);a.add_argument('--pras-samples',type=int,default=1024)
    a.add_argument('--julia',default='julia');a.add_argument('--install-pras',action='store_true')
    a.add_argument('--python-only',action='store_true');a.add_argument('--preflight',action='store_true')
    a.add_argument('--skip-tests',action='store_true',help='Only when regression was already run; recorded in metadata')
    args=a.parse_args()
    if min(args.samples,args.pras_samples)<2: a.error('Sample counts must be >=2')
    archive=args.archive.resolve(); root=(args.root or archive.parent/'GridTherm-v070c'/'GridTherm').resolve()
    if sha(archive)!=ZIP_HASH: raise ValueError('Unexpected frozen v0.7.0-C ZIP hash')
    if not root.exists():
        root.parent.mkdir(parents=True,exist_ok=True)
        if root.name!='GridTherm': raise ValueError('Extraction root must end in GridTherm')
        with zipfile.ZipFile(archive) as z:
            for i in z.infolist():
                target=(root.parent/i.filename).resolve()
                if root.parent not in target.parents: raise ValueError('Unsafe archive path')
            z.extractall(root.parent)
    verify(root)
    out=root/'external_benchmarks'/'rts_v070c'; out.mkdir(parents=True,exist_ok=True)
    source=root/'external_benchmarks'/'rts_source'; env=os.environ.copy();env['PYTHONPATH']=str(root/'src');env['PYTHONUTF8']='1'
    julia=shutil.which(args.julia)
    print('Python:',sys.executable,sys.version.split()[0],'; Julia:',julia or 'NOT FOUND',flush=True)
    if args.preflight: return
    metadata={'zip_sha256':ZIP_HASH,'python':sys.version,'python_executable':sys.executable,'python_samples':args.samples,'pras_samples':args.pras_samples,'regression':'skipped_by_request' if args.skip_tests else 'pending','python_reproduction':'pending','pras':'pending'}
    def save(): (out/'qualification_status.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    save()
    try:
        if not args.skip_tests:
            run([sys.executable,'-m','pytest','-q'],root,env,out/'qualification_tests.log');metadata['regression']='passed';save()
        run([sys.executable,'-m','gridtherm.rts_adequacy','--fetch','--samples',args.samples,'--output',out,'--data-dir',source],root,env,out/'qualification_python.log')
        check_python(root,out,source,args.samples);metadata['python_reproduction']='passed';save()
        if args.python_only: metadata['pras']='not_requested';return
        if not julia: metadata['pras']='blocked_julia_not_found';print('Install Julia >=1.10, then rerun with --install-pras.',flush=True);return
        project=root/'external_benchmarks'/'pras_env_v090';project.mkdir(exist_ok=True)
        if args.install_pras:
            specs=', '.join(f'Pkg.PackageSpec(name="{p}",version=v"{PRAS_VERSION}")' for p in PRAS_PACKAGES)
            run([julia,f'--project={project}','-e',f'using Pkg; @assert VERSION >= v"1.10"; Pkg.add([{specs}]); Pkg.status()'],root,env,out/'pras_install.log')
        smoke=out/'pras_deterministic_smoke.jl';smoke.write_text(SMOKE,encoding='utf-8')
        run([julia,f'--project={project}',smoke],root,env,out/'pras_smoke.log')
        # Preserve resolved Julia dependencies (no modifications to the frozen archive).
        for name in ('Project.toml','Manifest.toml'):
            shutil.copyfile(project/name,out/f'julia_{name}')
        run([julia,f'--project={project}','-t','auto',root/'benchmarks/rts_gmlc/pras_compare.jl',out,args.pras_samples],root,env,out/'qualification_pras.log')
        checks=comparison(out,args.samples,args.pras_samples)
        metadata['pras']='executed_comparison_review_required';metadata['comparison_status_counts']=checks.cross_software_status.value_counts().to_dict()
    except BaseException as ex:
        metadata['error']=str(ex);raise
    finally:
        verify(root);save()
    print('Evidence:',out,flush=True)

if __name__=='__main__': main()
