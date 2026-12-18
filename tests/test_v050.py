import numpy as np
import pytest
from gridtherm.decision_value import action,schedule,preupdate,calibrated_prob,evsi_normal

def test_cost_rule():
    assert action(np.array([.15,.17]),5).tolist()==[False,True]
    with pytest.raises(ValueError):action(.1,0)

def test_no_same_time_leakage_and_gap():
    h=np.array([0.,1.,2.,9.]);b=np.array([10.,11.,12.,13.]);y=np.array([12.,100.,np.nan,14.]);u=np.ones(4,bool)
    p,age=preupdate(h,y,b,u,0);assert p[1]==13 and p[2]==101 and p[3]==102 and age[3]==8
    y[1]=-999;p2,_=preupdate(h,y,b,u,0);assert p2[1]==p[1] and p2[2]!=p[2]

def test_cadence_elapsed():
    assert schedule(np.array([0,1,6,12,24]),6,0).tolist()==[True,False,True,True,True]
    assert not schedule(np.arange(10),0,0).any()

def test_probability_no_evaluation_truth():
    pred=np.array([0.,1.,2.,3.]);age=np.array([1.,2.,3.,4.]);truth=np.array([0.,2.,3.,4.]);cal=np.array([True,True,False,False]);p=calibrated_prob(pred,age,truth,cal,2.)
    truth[~cal]=1000;assert np.array_equal(p,calibrated_prob(pred,age,truth,cal,2.));assert np.all((p>0)&(p<1))

def test_evsi_zero_and_bounds():
    assert evsi_normal(260,5,260,0,1)==(0.,.5,.5,0.)
    for r in [1,5,20]:
        values=[evsi_normal(260,5,260,c,r) for c in [.1,.5,.9,.99]]
        assert all(0<=v[3]<=v[1] for v in values)
        assert np.all(np.diff([v[3] for v in values])>=0)

def test_evsi_symmetric_closed_form():
    # Equal losses and threshold at Gaussian mean: optimal classification error = acos(rho)/pi.
    for rho in [.2,.5,.8,.99]:
        eig,prior,post,v=evsi_normal(260,5,260,rho,1)
        assert post==pytest.approx(np.arccos(rho)/np.pi,abs=1e-9)
        assert v==pytest.approx(.5-post,abs=1e-9)

def test_evsi_information_not_decision_value():
    a=evsi_normal(245,5,260,.8,5);b=evsi_normal(265,5,260,.8,5)
    assert a[0]==b[0] and b[3]>a[3]*100

def test_probability_monotone_threshold():
    p=np.array([1.,2.,3.,4.]);age=np.array([1.,5.,20.,30.]);truth=np.array([1.,2.2,3.2,4.2]);cal=np.array([True,True,True,False])
    assert np.all(calibrated_prob(p,age,truth,cal,2.)<=calibrated_prob(p,age,truth,cal,3.))

def test_posterior_probability_independent_and_correlated():
    from gridtherm.posterior_decision import probabilities
    m=np.array([0.]);v=np.array([1.]);z=np.array([-2.,0.,2.]);
    assert np.allclose(probabilities(z,m,v,m,v,np.array([0.]),0),.5)
    p=probabilities(z,m,v,m,v,np.array([.8]),0);assert p[0]>.5 and p[1]==.5 and p[2]<.5

def test_posterior_evsi_control_variate():
    from gridtherm.posterior_decision import value
    assert value(.2,np.full(10,.2),5)[1]==0
    assert value(.5,np.array([.1,.9]),1)[1]==pytest.approx(.4)
