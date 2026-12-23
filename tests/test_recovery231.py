import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'development'/'recovery231'))
from recover import compare_rows,write
import gzip,json

def test_timing_excluded_not_physics():
    a=[dict(h=0,mode='adaptive',ens=1.,seconds=.1)];b=[dict(h=0,mode='adaptive',ens=1.,seconds=.3)]
    assert compare_rows(a,b)==0.
    b[0]['ens']=1.001
    with pytest.raises(ValueError):compare_rows(a,b)

def test_status_mismatch():
    with pytest.raises(AssertionError):compare_rows([dict(h=0,status='ranked')],[dict(h=0,status='other')])

def test_fields_cannot_disappear():
    with pytest.raises(AssertionError):compare_rows([dict(h=0,ens=0.)],[dict(h=0)])

def test_atomic_checkpoint_write(tmp_path):
    p=tmp_path/'checkpoint.json.gz';a=dict(fingerprint='dummy',rows=[dict(h=0,mode='adaptive',ens=0.)]);write(p,a)
    assert json.loads(gzip.decompress(p.read_bytes()))==a and len(list(tmp_path.iterdir()))==1
