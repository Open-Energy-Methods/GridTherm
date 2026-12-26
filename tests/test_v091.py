"""Small real replays, cache corruption and audit checks across optimization modes."""
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'development/gt228'))
import run as runner
import cache_integrity as cache

JOB = ("annual","full",45800,"adaptive")


@pytest.fixture
def short_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('cache228').mkdir()
    d,g,t,a = runner.inputs('hot','none',hours=8)[:4]
    case = (d,g,t,a,np.zeros(8,dtype=int),0)
    monkeypatch.setattr(runner,'case_inputs',lambda *args: case)
    sensor = runner.experiment_inputs(JOB[2],"stress",8,0)
    key = cache.identity(JOB,case,sensor,runner.__file__)
    return case,sensor,key


def test_resume_and_final_hit(short_case,monkeypatch):
    case,sensor,key = short_case
    d,g,t,a,c,warm = case
    clean = runner.replay_mpc(d,g,t,a,sensor,JOB[-1],warm=warm)
    path=Path("cache228/annual_full_45800_adaptive.csv.gz")
    cp=path.with_suffix(".checkpoint.json.gz")
    cache.checkpoint(cp,key,clean[:4])
    original=runner.replay_mpc
    def replay(*args,**kwargs):
        assert len(kwargs["prefix"])==4
        return original(*args,**kwargs)
    monkeypatch.setattr(runner,'replay_mpc',replay)
    assert runner.study(JOB)==str(path)
    monkeypatch.setattr(runner,'replay_mpc',lambda *args,**kwargs: pytest.fail("unexpected solve"))
    assert runner.study(JOB)==str(path)
    result=runner.study(JOB,read_only=True)
    expected=pd.DataFrame(clean).drop(columns="seconds")
    pd.testing.assert_frame_equal(result[expected.columns],expected,check_dtype=False,
                                  rtol=0,atol=1e-9)
    saved=json.loads(gzip.decompress(cp.read_bytes()))
    saved['rows'][0]['soc0']+=1
    cp.write_bytes(gzip.compress(cache.encode(saved)))
    with pytest.raises(ValueError,match='checkpoint digest'):
        cache.resume(cp,key,JOB,8,0)


def test_cache_damage(short_case):
    case,sensor,key=short_case
    p=Path(runner.study(JOB))
    raw=p.read_bytes()
    marker=cache.marker(p)
    meta=marker.read_bytes()
    marker.unlink()
    with pytest.raises(ValueError,match='legacy'):
        runner.study(JOB)
    marker.write_bytes(meta)
    p.write_bytes(raw[:10])
    with pytest.raises(ValueError,match='digest'):
        runner.study(JOB)
    p.write_bytes(raw)
    frame=runner.study(JOB,read_only=True)
    for bad in (frame.iloc[::-1],frame.iloc[:-1],frame.assign(mode='ranked'),
                frame.assign(score=False),frame.drop(columns='hot'),frame.assign(soc=np.nan)):
        data=gzip.compress(bad.to_csv(index=False).encode())
        p.write_bytes(data)
        marker.write_bytes(cache.encode(cache.metadata(data,key,bad)))
        with pytest.raises(ValueError):
            runner.study(JOB)
    p.write_bytes(raw)
    marker.write_bytes(meta)
    case[3][0]+=1
    with pytest.raises(ValueError,match='identity'):
        runner.study(JOB)


def test_identity(short_case,tmp_path,monkeypatch):
    case,sensor,key=short_case
    original=Path(runner.__file__)
    copy=tmp_path/'runner.py'
    copy.write_bytes(original.read_bytes()+b'\n')
    assert cache.identity(JOB,case,sensor,copy)!=key
    assert cache.identity((*JOB[:-1],'refined'),case,sensor,original)!=key
    assert cache.identity(JOB,(*case[:-1],1),sensor,original)!=key
    monkeypatch.setenv('OMP_NUM_THREADS','123')
    assert cache.identity(JOB,case,sensor,original)!=key


def test_frozen_direction_only():
    panel=pd.read_csv(ROOT/'research/qualification_v090/annual_seed_comparison.csv')
    for seed,block in panel.groupby('seed'):
        modes=block.set_index('mode')
        for mode in ('adaptive','refined'):
            assert modes.loc[mode,'ens'] < modes.loc['ranked','ens']
            assert modes.loc[mode,'lole'] > modes.loc['ranked','lole']


@pytest.mark.parametrize('flags',[[],['-O']])
def test_annual_negative_controls(flags,tmp_path):
    panel=tmp_path/'research/qualification_v090'
    shutil.copytree(ROOT/'research/qualification_v090',panel)
    shutil.copytree(ROOT/'tools',tmp_path/'tools',ignore=shutil.ignore_patterns('__pycache__'))
    code = """
from pathlib import Path
from tools.audit_annual_panel import audit
import json
import pandas as pd
root=Path('research/qualification_v090')
audit()
for file,col in [('qualification.json','thermal_violations'),
                 ('annual_seed_comparison.csv','seed'),
                 ('annual_energy_ledger.csv','ENS_MWh'),
                 ('45903/resume_validation.csv','max_numeric_difference'),
                 ('45900/paired_shortage_thresholds.csv','both_shortage')]:
    p=root/file
    saved=p.read_bytes()
    if file.endswith('.json'):
        q=json.loads(saved)
        q[col]=1
        p.write_text(json.dumps(q))
    else:
        f=pd.read_csv(p)
        f.loc[0,col]+=1
        f.to_csv(p,index=False)
    try:
        audit()
    except (ValueError, AssertionError):
        pass
    else:
        raise RuntimeError('accepted corrupt '+file)
    finally:
        p.write_bytes(saved)
"""
    subprocess.run([sys.executable,*flags,'-c',code],check=True,cwd=tmp_path)


def test_patch_inventory():
    sys.path.insert(0,str(ROOT/'tools'))
    import release_integrity as ri
    manifest = ROOT / ri.PATCH_MANIFEST
    entries = {line.split("  ", 1)[1] for line in manifest.read_text(encoding="utf-8").splitlines()}
    assert ri.verify(ROOT,ri.PATCH_MANIFEST) == len(entries)
    if (ROOT/'.git').exists():
        tracked = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
        assert set(tracked)-{''} == entries | {ri.PATCH_MANIFEST}


def test_legacy_audit_rejects_optimization():
    result=subprocess.run([sys.executable,'-O','tools/audit_public_evidence.py'],
                          cwd=ROOT, capture_output=True, text=True)
    assert result.returncode and 'without Python optimization' in result.stderr
