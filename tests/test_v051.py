import numpy as np
import pytest
from gridtherm.adaptive_monitoring import ResidualCDF,acquire,replay,decisions,score


def cdf():return ResidualCDF(np.array([-2.,-1.,0.,1.,2.]),np.array([1.,6.,24.,72.,168.]))

def test_cdf_vector_scalar_agree_and_monotonic():
    c=cdf();q=np.array([-5.,0.,5.]);ages=np.full(3,24.);p,pool=c.prob(q,ages)
    assert np.allclose(p,[c.scalar(x,a) for x,a in zip(q,ages)])
    assert np.all(np.diff(p)>=0) and np.all((p>0)&(p<1))

def test_adaptive_age_and_risk():
    pol=('a',-1,6,72,.6)
    assert not acquire(pol,1,1,1/6,5)
    assert acquire(pol,6,6,1/6,5)
    assert not acquire(pol,6,6,.99,5)
    assert acquire(pol,72,72,.99,5)

def test_unpurchased_target_cannot_change_predictions():
    h=np.arange(1.,9.);b=np.ones(8)*260;y=b.copy();pol=('fixed_6',6,0,0,0.)
    p,a,t,s,end=replay(h,y,b,pol,cdf(),260,5,(0.,0.));y[~t]=999
    z=replay(h,y,b,pol,cdf(),260,5,(0.,0.));assert np.array_equal(p,z[0]) and np.array_equal(t,z[2])

def test_same_time_target_not_used_and_state_carries():
    h=np.arange(1.,7.);b=np.ones(6)*260;y=np.array([260.,261.,262.,263.,264.,265.]);pol=('fixed_1',1,0,0,0.)
    full=replay(h,y,b,pol,cdf(),260,5,(0.,0.));first=replay(h[:3],y[:3],b[:3],pol,cdf(),260,5,(0.,0.));second=replay(h[3:],y[3:],b[3:],pol,cdf(),260,5,first[-1]);assert np.array_equal(full[0],np.r_[first[0],second[0]])
    y[2]=999;changed=replay(h,y,b,pol,cdf(),260,5,(0.,0.));assert changed[0][2]==full[0][2] and changed[0][3]!=full[0][3]

def test_missing_attempt_charged_not_assimilated():
    h=np.array([1.,2.,9.]);b=np.ones(3)*260;y=np.array([261.,np.nan,262.]);pol=('fixed_1',1,0,0,0.);p,a,t,s,_=replay(h,y,b,pol,cdf(),260,5,(0.,0.));assert t.sum()==3 and s.sum()==2 and a[-1]==8 and p[-1]==261
    z=score(y,p,np.full(3,.1),np.full(3,.1),t,s,260,5,'age');assert z['n']==2 and z['attempts']==3

def test_minimax_rule_matches_point_when_no_disagreement():
    p=np.array([.01,.1,.2,.9]);assert np.array_equal(decisions(p,p,5,'age'),decisions(p,p,5,'minimax'))
    assert decisions(np.array([.05]),np.array([.3]),5,'minimax')[0]

def test_timeline_validation():
    with pytest.raises(ValueError):replay([2,1],[0,0],[0,0],('fixed_1',1,0,0,0),cdf(),260,5,(0.,0.))

def test_selection_uses_calibration_not_test_outcomes():
    import pandas as pd
    from gridtherm.adaptive_monitoring import select
    rows=[];blocks=[]
    for name,family,loss in [('f','fixed',2),('a','adaptive',1)]:
        d=dict(month='2024-05',threshold=260.,ratio=5.,policy=name,family=family,rule='age',n=100,attempts=1,updates=1,loss=loss,fp=loss,fn=0,sse=1.,brier_sum=1.)
        rows += [dict(**d,split='cal'),dict(**d,split='test')];blocks.append(dict(**d,block=0))
    r=pd.DataFrame(rows);b=pd.DataFrame(blocks);s=select(r,b);r.loc[r.split=='test','loss']=999;z=select(r,b)
    assert s.policy.tolist()==z.policy.tolist() and s.total.tolist()!=z.total.tolist()
