import sys
from pathlib import Path
import math
import pytest
p=Path(__file__).resolve().parents[1]/"development"/"gt231b"
sys.path.insert(0,str(p))
from codec import encode,decode,digest
from restore_b import reconstruct

def group(rows):return {"fingerprint":"f","rows":rows}

def test_codec_exact_types_and_signed_zero():
    a=group([dict(h=0,mode="adaptive",flag=True,x=-0.,tiny=1e-300),
             dict(h=1,mode="adaptive",flag=False,x=1.0000000000000002,tiny=-1e-300)])
    b=decode(encode([a,a]))
    assert digest(a["rows"])==digest(b[0]["rows"])==digest(b[1]["rows"])
    assert math.copysign(1,b[0]["rows"][0]["x"])==-1

def test_codec_rejects_nonfinite():
    with pytest.raises(AssertionError):encode([group([dict(x=float("nan"))])])

def test_suffix_reconstruction_and_wrong_base():
    a=group([dict(h=0,mode="adaptive",x=1.)]);b=group([dict(h=1,mode="adaptive",x=2.)])
    r=dict(mode="adaptive",base_hours=1,end_hours=2,base_digest=digest(a["rows"]),full_digest=digest(a["rows"]+b["rows"]))
    assert reconstruct(a,b,r)["rows"]==a["rows"]+b["rows"]
    with pytest.raises(ValueError):reconstruct(group([dict(h=0,mode="adaptive",x=3.)]),b,r)

def test_incremental_matched_prefix_reconciliation():
    import pandas as pd
    from interval import compare
    a=pd.DataFrame(dict(h=[0],ranked=[1.],refined=[.5],adaptive=[0.]))
    b=pd.DataFrame(dict(h=[0,1],ranked=[1.,2.],refined=[.5,0.],adaptive=[0.,.1]))
    v=compare(a,b)
    assert v[0]["new_ENS_MWh"]==2. and v[2]["new_shortage_hours"]==1
    b.loc[0,"ranked"]=3.
    with pytest.raises(AssertionError):compare(a,b)
