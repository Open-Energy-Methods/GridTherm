import numpy as np
import pandas as pd
import pytest
from gridtherm.uncertainty import state_filter, schedule, thermal_posterior, draw_thermal, thermal_draw_predictions, interval_metrics

def test_state_current_target_not_used():
    h=np.arange(4.);y=np.array([1.,2.,3.,4.]); z=y.copy();z[2]=100
    m,v=state_filter(y,h,np.ones(4,bool),.9,.2,.1);mm,vv=state_filter(z,h,np.ones(4,bool),.9,.2,.1)
    np.testing.assert_allclose(m[:3],mm[:3]);assert m[3]!=mm[3];np.testing.assert_allclose(v,vv)

def test_missing_or_withheld_is_never_assimilated():
    h=np.arange(4.);y=np.array([1.,2.,3.,4.]);obs=np.array([True,False,True,True]);z=y.copy();z[1]=np.nan
    np.testing.assert_allclose(state_filter(y,h,obs,.8,.2,.1),state_filter(z,h,np.ones(4,bool),.8,.2,.1))

@pytest.mark.parametrize('phi',[1.,.85])
def test_elapsed_gap_equivalence(phi):
    x=state_filter(np.array([2.,3.]),np.array([0.,5.]),np.array([True,True]),phi,.3,.2)
    z=state_filter(np.array([2.,np.nan,np.nan,np.nan,np.nan,3.]),np.arange(6.),np.ones(6,bool),phi,.3,.2)
    np.testing.assert_allclose([a[-1] for a in x],[a[-1] for a in z])

def test_schedule():
    h=np.arange(10.);np.testing.assert_array_equal(schedule(h,3,3),[1,1,1,1,0,0,1,0,0,1]);np.testing.assert_array_equal(schedule(h,3,0),h<3)

def test_thermal_posterior_synthetic_and_no_leakage():
    rng=np.random.default_rng(42);n=2000;h=np.arange(n);a=10+np.sin(h/12)*5;i=40+rng.normal(0,8,n);y=np.zeros(n);y[0]=20;rho=np.exp(-1/8)
    for k in range(1,n):y[k]=rho*y[k-1]+(1-rho)*(a[k-1]+6+4*(i[k-1]/40)**2)+rng.normal(0,.1)
    tr=h<1500;p=thermal_posterior(y,a,i,h,tr);z=y.copy();z[~tr]+=500;pp=thermal_posterior(z,a,i,h,tr);np.testing.assert_allclose(p[1],pp[1]);assert np.isclose(p[1].sum(),1)
    d=draw_thermal(p,rng,1000);assert abs(np.median(d[:,0])-8)<1;assert abs(np.median(d[:,1])-6)<1;assert abs(np.median(d[:,2])-4)<1

def test_trajectory_does_not_use_future_targets():
    ix=pd.date_range('2024-01-01',periods=8,freq='h');d=np.array([[8,6,4,.1],[10,5,4,.2]]);a=np.ones(8)*10;i=np.ones(8)*40;y=np.arange(8.);z=y.copy();z[1:]+=100
    p,m=thermal_draw_predictions(d,ix,a,i,y,np.random.default_rng(5));q,_=thermal_draw_predictions(d,ix,a,i,z,np.random.default_rng(5));np.testing.assert_allclose(p,q);assert not m[0] and m[1:].all()

def test_interval_score():
    x=interval_metrics(np.array([0.,3.]),np.array([0.,0.]),np.array([-1.,-1.]),np.array([1.,1.]));assert x['coverage90']==.5;assert x['interval_score90']==22
