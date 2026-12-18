import numpy as np
import pytest
from scipy.linalg import expm
from gridtherm import reliability as r
from gridtherm.forecast_dispatch import pq_flow
from gridtherm.network_ac_screen import TIE_I_MAX
from gridtherm.network_dispatch import PF

@pytest.mark.parametrize('lam,mu',[(.001,.1),(.005,.04),(0.,0.)])
def test_ctmc_exact(lam,mu):
    assert np.allclose(r.ct_transition(lam,mu),expm([[-lam,lam],[mu,-mu]]),atol=1e-14)

def test_stationary_and_matching():
    states,P=r.joint_matrix();pi=r.stationary(P);M,marg=r.matched_transitions()
    assert np.allclose(P.sum(1),1) and np.allclose(pi@P,pi)
    assert np.isclose(pi@states[:,0],.1)
    for j in range(3):
        p=r.stationary(M[j]);assert np.isclose(p[1],marg[j,0]);assert np.isclose(p[0]*M[j,0,1],marg[j,1]);assert np.isclose(pi@states[:,j+1],p[1])
    assert pi@(states[:,1]*states[:,2])>marg[0,0]*marg[1,0]

def test_independent_exact_and_constant_marginals():
    a=r.exact_network('matched_constant');b=r.exact_network('independent_weather');c=r.exact_network('shared_weather')
    assert np.isclose(a['eens'],b['eens']) and np.isclose(a['lole'],b['lole'])
    assert c['eens']>a['eens'] and c['lole']<a['lole']
    assert a['loss_by_topology'][0]==15

def test_common_random_inputs_and_reproducibility():
    a=r.trajectory(17,'shared_weather',72,24);b=r.trajectory(17,'independent_weather',72,24);c=r.trajectory(17,'shared_weather',72,24)
    for i in [0,1,3,5]:assert np.array_equal(a[i],b[i])
    for x,y in zip(a,c):assert np.array_equal(x,y)

@pytest.mark.parametrize('policy',range(5))
def test_island_is_not_served(policy):
    n=48;load=np.full((n,2),5.);st,ev,tr=r.simulate(np.full(n,20.),load,np.zeros(n,np.int64),np.arange(n)%24,*r.matrices(),policy,0,True)
    assert st[0]==480 and st[1]==20 and st[2]==48 and st[3]==1 and st[4]==48
    assert st[7]==0 and st[8]==0 and st[14]<1e-10 and not np.any(tr[:,:2])

def test_causal_dispatch_and_energy():
    a,d,top,w,down,hod=r.trajectory(21,'shared_weather',72,24);st,e,tr=r.simulate(a,d,top,hod,*r.matrices(),4,24,True);b=d.copy();b[60:]*=2
    st2,e2,tr2=r.simulate(a,b,top,hod,*r.matrices(),4,24,True)
    assert np.array_equal(tr[:60],tr2[:60]);assert st[8]==0 and st[14]<1e-10 and st[17]<=3.+1e-8

def test_ac_root_comparison():
    co,A,Z,H=r.matrices();rng=np.random.default_rng(96)
    for top in range(8):
        for _ in range(8):
            p=np.zeros(2);b=np.array([.09,.09,.05,.05,float(bool(top&1)),float(bool(top&2)),*([TIE_I_MAX]*4)])
            r.allocate(p,rng.uniform(0,15,2)*co[top],A[top],b)
            k,v,res=r.ac_current(p,Z[top],H[top]);ref=pq_flow(p,p*np.tan(np.arccos(PF)),[bool(top&1),bool(top&2)],bool(top&4))
            assert ref['ok'] and np.max(np.abs(k-ref['k']))<1e-9 and res<1e-9
            assert np.allclose(v[co[top]],ref['v'][co[top]],atol=1e-9)
            assert np.max(A[top]@p-b)<1e-10

def test_cap_uses_worst_case_and_temperature_bound():
    for dynamic in (False,True):
        k=r.cap(90.,18.,40.,True,dynamic);eo,eg=r.heat(k,40.,True);o=r.AO*90+(1-r.AO)*eo;g=r.AG*18+(1-r.AG)*eg
        assert max(90,o)<=95 and max(90,o)+max(18,g)<=110
        assert k<=(1.3 if dynamic else 1.)
