import numpy as np
import pytest
from gridtherm.storage_mpc import action,replay,persistence,seasonal
from gridtherm.storage_oracle import solve

def test_analytic():
    r=replay([-4,4],persistence,4,4,eta=.5,reserve_value=.25)
    assert r['eens']==pytest.approx(3)

def test_causality():
    a=replay([-2,1,2,3],seasonal,2,4)
    b=replay([-2,1,-9,-9],seasonal,2,4)
    for k in ('charge','discharge','soc'): np.testing.assert_allclose(a[k][:2],b[k][:2])

def test_constraints():
    net=np.random.default_rng(42).normal(size=96)
    r=replay(net,seasonal,1,3)
    assert np.all(r['charge']<=np.minimum(1,np.maximum(-net,0))+1e-8)
    assert np.all(r['discharge']<=np.minimum(1,np.maximum(net,0))+1e-8)
    assert np.all((r['soc']>=0)&(r['soc']<=3))
    np.testing.assert_allclose(np.diff(np.r_[0,r['soc']]),.95*r['charge']-r['discharge']/.95,atol=1e-8)
    assert solve(net,1,3,terminal=r['soc'][-1])['eens']<=r['eens']+1e-8

def test_seasonal():
    np.testing.assert_array_equal(seasonal(np.arange(24),25),np.r_[23,np.arange(24)])

def test_zero(): assert replay([1,-2,3],persistence,0,0)['eens']==4

def test_bad_forecast():
    with pytest.raises(ValueError): replay([1,2],lambda x,h: np.zeros(h),1,2)

@pytest.mark.parametrize('args',[([1],1,2,3),([1],1,2,0,0),([np.nan],1,2,0)])
def test_invalid(args):
    with pytest.raises(ValueError): action(*args)
