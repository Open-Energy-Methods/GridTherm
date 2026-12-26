import sys
from pathlib import Path
import pytest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'development'/'gt231c'))
from restore_c import KEYS,apply_layer,digest
from tradeoff import compare

def fixture():
    bases={};layers=[];groups=[]
    for s,m in sorted(KEYS):
        base={'fingerprint':str(s),'rows':[dict(h=0,mode=m,ens=0.)]}
        tail={'fingerprint':str(s),'rows':[dict(h=1,mode=m,ens=1.)]}
        bases[s,m]=base;groups.append(tail)
        layers.append(dict(seed=s,mode=m,base_hours=1,end_hours=2,base_digest=digest(base['rows']),full_digest=digest(base['rows']+tail['rows'])))
    return bases,layers,groups

def test_chain_reconstructs_six():
    bases,layers,groups=fixture();out=apply_layer(bases,layers,groups)
    assert set(out)==KEYS and all(v['rows'][1]['ens']==1 for v in out.values())

def test_chain_rejects_duplicate_and_missing():
    b,l,g=fixture()
    with pytest.raises(ValueError):apply_layer(b,l[:-1],g[:-1])
    l[-1]=l[0]
    with pytest.raises(ValueError):apply_layer(b,l,g)

def test_tradeoff_energy_frequency_disagree():
    frame=pd.DataFrame(dict(h=[0,1,2],ranked=[4.,0.,0.],refined=[1.,1.,0.],adaptive=[2.,0.,0.]))
    r=compare(frame,45901,'test')[0]
    assert r['ENS_delta_MWh']==-2 and r['shortage_hours_delta']==1 and r['mode_only_hours']==1 and r['both_hours']==1

def test_tradeoff_contiguity_and_finite():
    f=pd.DataFrame(dict(h=[4,5],ranked=[1.,0.],refined=[0.,0.],adaptive=[0.,1.]))
    assert len(compare(f,45901,'test',4))==12
    with pytest.raises(ValueError):compare(f,45901,'test',0)
    f.loc[0,'refined']=float('nan')
    with pytest.raises(ValueError):compare(f,45901,'test',4)
