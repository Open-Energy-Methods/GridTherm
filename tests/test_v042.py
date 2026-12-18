import numpy as np
import pandas as pd
from gridtherm.rolling import trajectory,origins
from gridtherm.gap_qualification import bridge,windows
from gridtherm.sign_qualification import positive_draws,positive_weights
from gridtherm.loading_guide import Params,exact_step,simulate
from gridtherm.bayes_calibration import prior_sim,sbc
from gridtherm.cascade_uncertainty import propagate_force

def synthetic_thermal():
    p=np.tile([8.,10.,2.],(4,1));m=np.zeros(4);C=np.eye(4)*.1;phi=np.full(4,.6);Q=np.eye(4)*.04+np.full((4,4),.01);e=np.zeros((30,4));e[3]=[.1,-.2,.3,.4]
    return p,m,C,phi,Q,e

def test_thermal_joint_moments_mc():
    model=synthetic_thermal();y=np.full((30,4),25.);a=np.full(30,10.);q=np.ones(30);mu,cov=trajectory(model,y,a,q,3,6,'AR');samples=trajectory(model,y,a,q,3,6,'AR',np.random.default_rng(42),40000)[-1];assert np.max(abs(samples.mean(0)-mu))<.015;assert np.max(abs(np.cov(samples.T)-cov))<.015;assert cov[0,1]>0

def test_thermal_future_targets_do_not_affect_prediction():
    model=synthetic_thermal();y=np.full((30,4),25.);a=np.full(30,10.);q=np.ones(30);mu,cov=trajectory(model,y,a,q,3,6);y[4:]=500;model[-1][4:]=100;mu2,cov2=trajectory(model,y,a,q,3,6);assert np.array_equal(mu,mu2);assert np.array_equal(cov,cov2)

def test_rolling_disjoint_and_no_gap_crossing():
    h=np.r_[np.arange(12),np.arange(15,35)];mask=np.ones(len(h),bool);o=origins(h,mask,6);assert all(h[i+6]-h[i]==6 for i in o);assert all(j-i>=6 for i,j in zip(o,o[1:]));assert len(o)>0

def test_bridge_matches_dense_gaussian_conditioning():
    h=np.array([0.,1.,3.,5.]);phi=.8;q=.3;r=.2;P=q/(1-phi**2);K=P*phi**abs(h[:,None]-h[None,:])+r*np.eye(len(h));m,v=bridge(0.,P,h,phi,q,r,1.5);assert np.allclose(m,K[:-1,-1]/K[-1,-1]*1.5);assert np.allclose(v,np.diag(K)[:-1]-K[:-1,-1]**2/K[-1,-1]);m0,v0=bridge(0.,P,h,phi,q,r);assert np.allclose(m0,0);assert np.all(v<=v0)

def test_gap_windows_disjoint_with_observed_endpoints():
    h=np.arange(100);y=np.ones(100);y[20:25]=np.nan;w=windows(h,y,np.ones(100,bool),6);assert all(np.isfinite(y[s-1:e+1]).all() for s,e in w);assert all(s2>e for (_,e),(s2,_) in zip(w,w[1:]))

def test_truncated_posterior_matches_rejection():
    rng=np.random.default_rng(42);g=np.array([[1.,20.,2.,0.],[2.,30.,2.,0.]]);p=np.array([.5,.5]);m=np.array([[0.,2.,-.3],[0.,2.,.4]]);V=np.tile(np.eye(3),(2,1,1));V[:,0,2]=V[:,2,0]=.4;b=np.array([2.,2.]);an=5.;post=(g,p,m,V,b,an);weights,_=positive_weights(post);s=positive_draws(post,rng,25000);assert np.all(s[:,5]>0);assert abs(np.mean(s[:,0]==1)-weights[0])<.015
    from gridtherm.bayes_force import draws
    raw=draws(post,rng,60000);ref=raw[raw[:,5]>0];assert np.max(abs(s[:,3:7].mean(0)-ref[:,3:7].mean(0)))<.025

def test_sbc_reproducibility():
    a=sbc(2,seed=12);b=sbc(2,seed=12);pd.testing.assert_frame_equal(a,b);assert len(a)==14;assert a['rank'].between(0,1).all()

def test_cascade_force_equilibrium():
    s=np.array([[10.,20.,1.,270.,3.,1.,.1]]);paths=np.full((11,1,4),25.);f=propagate_force(s,np.array([5.]),paths,np.array([2.]));assert np.allclose(f,282.)

def test_loading_guide_step_and_rated_equilibrium():
    p=Params();eq=p.steady(1.,20.);assert np.isclose(eq[0],80);assert np.isclose(eq[1]-eq[2],18.04);assert np.allclose(exact_step(eq,1.,20.,60.,p),eq);s=[20,0,0];assert np.allclose(exact_step(exact_step(s,.8,20,20,p),.8,20,40,p),exact_step(s,.8,20,60,p))

def test_loading_guide_time_alignment():
    p=Params();k=[0,1,1];a=[20]*3;right,_=simulate(k,a,1,p,alignment='right');left,_=simulate(k,a,1,p,alignment='left');assert right[1,0]>left[1,0]

def test_external_score_pairing_and_unobserved_targets():
    from gridtherm.external_validation import score
    import pytest
    p=pd.DataFrame([dict(origin='2025-01-01T00:00:00Z',horizon_h=1,target='force',model=m,timestamp='2025-01-01T01:00:00Z',mean=5.,lo90=4.,hi90=6.) for m in ['a','b']]);t=pd.DataFrame([dict(timestamp='2025-01-01T01:00:00Z',target='force',value=5.)]);s=score(p,t);assert (s.rmse==0).all();assert (s.coverage90==1).all();t.value=np.nan;assert (score(p,t).n==0).all()
    with pytest.raises(ValueError):score(p.assign(timestamp='2025-01-01T02:00:00Z'),t)
    with pytest.raises(ValueError):score(pd.concat([p,p]),t)
