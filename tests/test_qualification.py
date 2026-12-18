import numpy as np
import pytest
from scipy.integrate import solve_ivp
from gridtherm.qualification import SPECS,network,names,sim
from gridtherm.mechanics import spring_response

@pytest.mark.parametrize('name',list(SPECS))
def test_thermal_network(name):
    p=np.geomspace(.04,1.3,len(names(name)));A,B=network(name,p);n=len(A)
    assert np.max(np.linalg.eigvals(A).real)<0
    assert np.allclose(A@np.ones(n)+B[:,0],0)
    u=np.tile([8.,1.,.1],(121,1));x0=np.arange(n)+10.;dt=.05
    x=sim(name,p,u,x0,dt);reference=solve_ivp(lambda t,x:A@x+B@u[0],(0,6),x0,t_eval=np.arange(121)*dt,rtol=1e-10,atol=1e-10).y.T
    assert np.allclose(x,reference,atol=1e-7)
    # Reciprocity: for a tree find positive weights satisfying C_i*a_ij=C_j*a_ji.
    C=np.full(n,np.nan);C[0]=1
    for _ in range(n):
        for i,j in SPECS[name][1]:
            if np.isfinite(C[i]):C[j]=C[i]*A[i,j]/A[j,i]
            elif np.isfinite(C[j]):C[i]=C[j]*A[j,i]/A[i,j]
    assert np.all(C>0)
    assert np.allclose(C[:,None]*A,(C[:,None]*A).T)
    assert np.isclose(C@(A@x0+B@u[0]),C@((B[:,0]*(u[0,0]-x0))+B[:,1:]@u[0,1:]))

@pytest.mark.parametrize('name',list(SPECS))
def test_zoh_causality(name):
    p=np.ones(len(names(name)));n=SPECS[name][0];u=np.zeros((10,3));v=u.copy();v[-1]=100
    assert np.allclose(sim(name,p,u,np.ones(n),.1),sim(name,p,v,np.ones(n),.1))

def test_parallel_springs():
    B=np.array([[-1,-1],[1,1]]);x,f=spring_response(B,[2,3],[.1,0]);assert np.isclose(x[1],.04);assert np.allclose(f,[-.12,.12]);assert np.allclose(B@f,0)

def test_free_expansion():
    B=np.array([[-1,0],[1,-1],[0,1]]);x,f=spring_response(B,[2,4],[.1,.2]);assert np.allclose(x,[0,.1,.3]);assert np.allclose(f,0)

def test_reject_invalid_spring():
    with pytest.raises(ValueError):spring_response([[-1],[1]],[0],[1])

from gridtherm.reference_physics import winding_loss,onan_rejection,winding_convection,vertical_plate_nusselt,four_state_rhs,oil_observations

def test_reference_rated_and_reverse():
    assert winding_loss(1,100,20,1)==120
    assert onan_rejection(40,40,120)==120
    assert onan_rejection(-40,40,120)==-120
    assert winding_convection(10,10,40,1)==40
    assert winding_convection(0,10,40,1)==0
    assert np.isclose(vertical_plate_nusselt(0,2),.825**2)
    assert oil_observations(50,120,120,20)==(60,40)

def test_reference_energy_balance():
    C=np.array([20,4,5,10]);P=np.array([10,20,30]);T=np.array([50,55,60,65]);q=lambda a,b:2*(a-b)
    rhs=four_state_rhs(T,C,P,20,q,[q,q,q]);assert np.isclose(C@rhs,P.sum()-q(T[0],20))
    assert np.allclose(four_state_rhs([50,55,60,65],C,P,20,q,[q,q,q]),0)
