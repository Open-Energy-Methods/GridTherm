import numpy as np
import pytest
from gridtherm.sequential_dp import BeliefDP,replay,metrics,lag_q

@pytest.fixture(scope='module')
def model():return BeliefDP(.25,.8,5,step=1,span=8,max_age=12)

def test_kernel(model):
    assert np.min(model.K)>=0
    np.testing.assert_allclose(model.K.sum(axis=2),1,atol=1e-14)

def test_terminal(model):
    a,v=model.solve(1,.1)
    assert not a.any()
    np.testing.assert_allclose(v[:,:,0],model.risk)

def test_two_step_independent_bellman(model):
    a,v=model.solve(2,.1)
    for i,j in [(0,8),(3,7),(9,10),(11,6)]:
        skip=model.risk[min(i+1,11),j]
        reset=sum(float(k)*float(r) for k,r in zip(model.K[i,j],model.risk[0]))
        buy=.1+.8*reset+.2*skip
        assert v[i,j,0]==pytest.approx(model.risk[i,j]+min(skip,buy))
        assert a[2,i,j,0]==(buy<skip-1e-12)

def test_budget_monotonicity(model):
    a,v=model.solve(12,.1,budget=3)
    assert not a[:,:,:,0].any()
    assert np.all(np.diff(v,axis=2)<=1e-10)
    _,u=model.solve(12,.1)
    assert np.all(u[:,:,0]<=v[:,:,3]+1e-10)

def test_failure_never_buy():
    m=BeliefDP(.2,0,5,span=8,max_age=12)
    a,_=m.solve(12,.1)
    assert not a.any()

def test_zero_budget_equals_no_reads(model):
    a,v=model.solve(4,.1,budget=0)
    assert not a.any()
    expected=sum(model.risk[np.minimum(np.arange(model.age)+k,model.age-1)] for k in range(4))
    np.testing.assert_allclose(v[:,:,0],expected)

def test_causality_and_failure(model):
    h=np.array([1.,2.,3.,5.]);y=np.array([260.,np.nan,270.,250.]);base=np.full(4,260.)
    t=replay(h,y,base,(0,1),260,model,'fixed_1')
    np.testing.assert_allclose(t.pred,[261,260,260,270])
    np.testing.assert_array_equal(t.age,[1,1,2,2]);assert t.attempt.sum()==4 and t.success.sum()==3
    y[2]=999;u=replay(h,y,base,(0,1),260,model,'fixed_1')
    np.testing.assert_array_equal(t.pred[:3],u.pred[:3]);np.testing.assert_array_equal(t.p[:3],u.p[:3])

def test_weekly_budget(model):
    h=np.arange(1.,337.);y=np.full(len(h),260.);base=y.copy()
    t=replay(h,y,base,(0,0),260,model,'fixed_1',cap=3)
    assert t.attempt.sum()==6
    assert (t.groupby(((t.h-1)//168).astype(int)).attempt.sum()==3).all()

def test_lag_pairs_use_real_time():
    h=np.r_[np.arange(12),np.arange(40,52)];q,n=lag_q(h,h.astype(float),np.ones(len(h),bool),1)
    assert n==22 and q==1

def test_metrics_cost_counts_failed_attempts(model):
    t=replay(np.arange(1.,4.),np.array([259.,np.nan,261.]),np.full(3,260.),(0,0),260,model,'fixed_1')
    m=metrics(t,260,5,.1);assert m['n']==2 and m['attempts']==3 and m['updates']==2
    assert m['total_per_hour']==pytest.approx((m['loss']+.3)/2)

def test_withheld_force_does_not_change_adaptive_trajectory(model):
    h=np.arange(1.,9.);y=np.arange(260.,268.);base=np.full(8,260.)
    t=replay(h,y,base,(0,0),260,model,'adapt_6_72_0.9');y[0]=400
    u=replay(h,y,base,(0,0),260,model,'adapt_6_72_0.9')
    assert not t.attempt.iloc[0]
    np.testing.assert_array_equal(t.pred,u.pred);np.testing.assert_array_equal(t.attempt,u.attempt)

def test_synthetic_bellman_monte_carlo():
    from gridtherm.sequential_audit import synthetic
    s=synthetic(n=2000).set_index('policy');d=s.loc['dp']
    assert abs(d.mean_loss-d.bellman_value)<4*d.mc_se
    assert d.mean_loss<s.drop('dp').mean_loss.min()
