import itertools
import numpy as np
from gridtherm.rts_adequacy import copt,exact_copper,cut_ens,lp_ens,probs,simulate,git_blob

def test_exact_enumeration():
    u=np.array([[0,2,4,1],[1,3,9,1],[2,1,3,2]])
    p=np.zeros(7)
    for st in itertools.product((0,1),repeat=3):
        prob=np.prod([1-r/(f+r) if on else r/(f+r) for on,(_,c,f,r) in zip(st,u)])
        p[sum(int(c)*on for on,(_,c,f,r) in zip(st,u))]+=prob
    assert np.allclose(copt(u),p,atol=1e-14)
    d=np.array([[1.1,1.5,0],[4.0,0,0],[7,0,0],[0,0,0]])
    e,h=exact_copper(d,np.zeros_like(d),u)
    gap=np.maximum(d.sum(1)[:,None]-np.arange(7),0)
    assert np.isclose(e,(gap*p).sum()) and np.isclose(h,((gap>0)*p).sum())

def test_cut_lp():
    rng=np.random.default_rng(705)
    for _ in range(64):
        d=rng.uniform(-1000,1000,3);tr=rng.choice([0,175,500,1175],3)
        assert abs(cut_ens(d,tr)-lp_ens(d,tr))<1e-8

def test_cut_limits():
    d=np.array([[-10,3,9],[3,4,5],[-5,-2,-1]])
    assert np.allclose(cut_ens(d,np.zeros_like(d)),np.maximum(d,0).sum(1))
    assert np.allclose(cut_ens(d,np.full_like(d,100)),np.maximum(d.sum(1),0))

def test_ctmc():
    f,r=1/450,1/50;p,q=probs(f,r)
    assert np.isclose(p/(p+q),.1) and np.isclose(p+q,1-np.exp(-(f+r)))

def test_mc_reproducibility():
    l=np.full((24,3),8.);r=np.zeros_like(l);u=np.array([[0,10,40,4],[1,10,40,4],[2,10,40,4]])
    t=np.array([[0,1,2,.5,10],[0,2,2,.5,10],[1,2,2,.5,10]])
    x=simulate(l,r,u,t,8,7);y=simulate(l,r,u,t,8,7)
    assert x.equals(y) and (x.copper_eue<=x.network_eue+1e-8).all() and (x.network_eue<=x.isolated_eue+1e-8).all()

def test_git_blob():
    assert git_blob(b'')=='e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'
