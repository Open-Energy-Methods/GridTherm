import numpy as np
import pytest
from gridtherm.storage_oracle import solve

def test_analytic():
    r=solve([-4,4],4,4,eta=.5)
    assert r['eens']==pytest.approx(3)
    assert r['soc'][-1]==pytest.approx(0)

def test_zero():
    assert solve([-3,2,4],0,0)['eens']==6

def test_chronology():
    assert solve([4,-4],4,4)['eens']==4

def test_nested():
    rng=np.random.default_rng(42)
    for _ in range(20):
        net=rng.normal(size=72)
        a=solve(net,1,3); b=solve(net,2,3); c=solve(net,2,6)
        assert c['eens']<=b['eens']+1e-8<=a['eens']+2e-8
        np.testing.assert_allclose(np.diff(np.r_[0,b['soc']]),.95*b['charge']-b['discharge']/.95,atol=1e-8)
        assert np.all(b['charge']*b['discharge']==0)

@pytest.mark.parametrize('args',[([],1,1),([np.nan],1,1),([1],-1,1),([1],1,-1)])
def test_invalid(args):
    with pytest.raises(ValueError): solve(*args)
