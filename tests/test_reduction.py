import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from gridtherm.reduction import reduced_matrices,reduced_sim,causal_filter,spring_audit,design,fit_force
from gridtherm.annual import simulate,partitions

def test_reduced_exact_equal_rates():
    p=[.1,.1,1,2,3];u=np.tile([10.,1.,.2],(31,1));x0=[15.,18.];A,B=reduced_matrices(p)
    sol=solve_ivp(lambda t,x:A@x+B@u[0],(0,30),x0,t_eval=np.arange(31),rtol=1e-10,atol=1e-11).y.T
    assert np.allclose(reduced_sim(p,u,x0,1),sol,atol=1e-8)

def test_reduced_causal():
    p=[.1,.1,1,2,3];u=np.tile([10.,1.,.2],(31,1));v=u.copy();v[20:]=100
    assert np.allclose(reduced_sim(p,u,[15,18],1)[:21],reduced_sim(p,v,[15,18],1)[:21])

def test_filter_gaps_and_future():
    ix=pd.to_datetime(['2024-01-01 00:00','2024-01-01 01:00','2024-01-01 05:00','2024-01-01 06:00']); v=np.array([1.,2.,9.,8.]);z=causal_filter(v,ix,2)
    assert np.allclose(z,[1,1,9,9]);v[-1]=99;assert np.allclose(z,causal_filter(v,ix,2))

def test_force_fit_no_future_target_leakage():
    X=np.c_[np.ones(8),np.arange(8),-np.arange(8)**2];y=np.arange(8.)+10;train=np.arange(8)<5
    p=fit_force(X,y,train,'instant_diff');y[~train]=1e6;assert np.allclose(p,fit_force(X,y,train,'instant_diff'))

def test_annual_resets_and_target_independence():
    ix=pd.to_datetime(['2024-06-30 22:00','2024-06-30 23:00','2024-07-01 00:00','2024-07-01 01:00','2024-07-01 04:00','2024-07-01 05:00']);y=np.array([5.,6.,7.,8.,9.,10.]);a=np.ones(6)*10;I=np.ones(6)*40
    p=[2,2,3];z,m=simulate(ix,a,I,y,p);assert list(m)==[False,True,False,True,False,True];assert partitions(ix)==[(0,2),(2,4),(4,6)]
    y[m]=999;zz,_=simulate(ix,a,I,y,p);assert np.allclose(z,zz)

def test_annual_training_index_no_out_of_bounds():
    ix=pd.date_range('2024-01-01',periods=3,freq='h');assert partitions(ix)==[(0,3)]

def test_independent_spring_assembly():
    a=spring_audit();assert a['cases']==100;assert a['max_force_difference_N']<1e-7;assert a['max_equilibrium_residual_N']<1e-7
