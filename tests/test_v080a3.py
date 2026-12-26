import numpy as np
import pytest
from gridtherm.cigre_mpc_v080a3 import *

def test_rating():
    with pytest.raises(ValueError): Rating(2,3,1)
    with pytest.raises(ValueError): Rating(reserve=1)

def test_causal():
    d,g,t,a,s=inputs('hot','T1');x=forecast(d,g,t,a,27,30);d[28:]*=2;g[28:]=0;a[28:]+=20;y=forecast(d,g,t,a,27,30)
    for i in (0,1,3): assert np.array_equal(x[i],y[i])
    assert x[2]==y[2]

@pytest.mark.parametrize('rating',[Rating(0,0,0),Rating(),Rating(2,3,2.4)])
def test_replay(rating):
    rows=replay('hot','none',rating,hours=4)
    for j in (1,2):
        soc=np.array([r[f'soc{j}'] for r in rows]);ch=np.array([r[f'ch{j}'] for r in rows]);dis=np.array([r[f'dis{j}'] for r in rows]);q=np.array([r[f'q{j}'] for r in rows]);assert np.max(abs(np.diff(np.r_[0,soc])-ETA*ch+dis/ETA))<1e-7
        assert np.max(np.hypot(ch-dis,q))<=rating.inverter+1e-7
    assert max(r['hot'] for r in rows)<=HOT_MAX+1e-7
    assert max(r['solver_difference'] for r in rows)<1e-7

def test_fallback(monkeypatch):
    import gridtherm.cigre_mpc_v080a3 as m
    orig=m.make_plan
    def fail_long(d,*args,**kw):
        if len(d)>1:raise RuntimeError('injected failure')
        return orig(d,*args,**kw)
    monkeypatch.setattr(m,'make_plan',fail_long)
    d,g,t,a,s=inputs('hot','none');p,c,status=m.decide(d[:3],g[:3],t[:3],a[:3],s,np.ones(2),0,Rating())
    assert status=='fallback' and np.allclose(p['soc'][0],1) and not p['ch'].any() and not p['dis'].any()
