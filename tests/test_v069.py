import numpy as np
from gridtherm.cigre_reliability_refine import *
from gridtherm.cigre_reliability import trajectory as old_trajectory
from gridtherm.cigre_reliability_ensemble import intervals

def test_trajectory_preservation():
    for mode in MODES:
        for x,y in zip(trajectory(1,mode,48,24),old_trajectory(1,mode,48,24)):assert np.array_equal(x,y)

def test_unaligned_exogenous_matched():
    a=trajectory(2,'shared_weather',240,24);b=trajectory(2,'shared_unaligned',240,24)
    for i in (0,1,2,4):assert np.array_equal(a[i],b[i])
    assert b[5].shape==(264,17)

def test_ranked_feasible_and_no_worse_than_head():
    for code in (0,1,2,4,3):
        _,Z,C,w,off,lim,co,av=matrices(np.array([code]));d=DEMAND*1.1*co[0];inj=-.25*(PV+WIND)*co[0];args=(d,inj.astype(complex),Z[0],C[0],w[0],off[0],lim[0],co[0]);f,served,k,mn,mx,ok=ranked_allocate(*args);head=allocation(*args,True)
        assert ok and served.real.sum()>=head[1].real.sum()-1e-8 and np.all(served.real<=d.real+1e-8)
        good,kk,*_=flow(served+inj,Z[0],C[0],w[0],off[0],lim[0],co[0]);assert good and np.max(abs(k-kk))<1e-7

def test_blackout_no_inverter():
    code=np.full(24,3);m=matrices(code);a=np.full(24,18.);d=np.tile(DEMAND,(24,1));r=np.tile(PV+WIND,(24,1));o,s=simulate69(a,d,r,*m,True,True,np.array([4,9]),0,0.,0,0.,True,True);assert np.allclose(o[:,0],DEMAND.real.sum()) and not np.any(s) and not np.any(o[:,15:])

def test_reactive_inverter_and_energy_limits():
    a,d,r,codes,_,_=trajectory(0,'shared_weather',168,24);m=matrices(codes);out,s=simulate69(a,d,r,*m,True,True,np.array([4,9]),0,0.,0,0.,True,True)
    assert not out[:,9].any() and out[:,17].max()<=SMAX+1e-9 and np.max(abs(np.diff(out[:,8])-ETA*out[1:,6]+out[1:,7]/ETA))<1e-9
    assert not np.any((out[:,6]>1e-9)&(out[:,7]>1e-9))

def test_head_baseline_equivalence():
    a,d,r,codes,_,_=trajectory(0,'shared_weather',72,24);m=matrices(codes);args=(a,d,r,*m,True,True,np.array([4,9]),24,0.,0,0.)
    x,s=simulate69(*args,False,False);y,t=baseline_simulate(*args,True)
    assert np.allclose(x[:,:15],y,atol=1e-10) and np.allclose(s,t,atol=1e-10)

def test_rare_stationary_estimator():
    x=exact_rare_event(50000);assert abs(x.exact.iloc[0]-.0005304)<1e-7;assert abs(x.estimate.iloc[1]-x.exact.iloc[1])<5*x.se.iloc[1];assert x.se.iloc[1]<x.se.iloc[0]/10

def test_paired_interval():
    m,l,h=intervals([1,2,3,4]);assert l<m<h and abs(m-2.5)<1e-12


def test_signed_seed_rejection_and_fallback():
    _,Z,C,w,off,lim,co,av=matrices(np.array([0]));d=DEMAND*1.1;inj=-(PV+WIND).astype(complex);args=(Z[0],C[0],w[0],off[0],lim[0],co[0]);assert not flow(inj,*args)[0];assert not ranked_allocate(d,inj,*args)[-1];assert ranked_allocate(d,np.zeros(14,complex),*args)[-1]

def test_exact_markov_count_moments():
    from gridtherm.cigre_reliability_markov_exact import chains,count_moments
    p,mean,var,any_=count_moments(np.array([[.9,.1],[.9,.1]]),np.array([False,True]),10)
    assert np.allclose([p,mean,var,any_],[.1,1.,.9,1-.9**10],atol=1e-10)
    c=chains();a=count_moments(*c['matched_constant']);b=count_moments(*c['shared_weather']);assert b[0]>a[0]*5 and b[2]>a[2]

def test_seed_probe_recovers_feasible_intermediate_point():
    from gridtherm.cigre_signed_seed_probe import recover_seed
    _,Z,C,w,off,lim,co,av=matrices(np.array([0]));d=DEMAND*1.1;inj=-(PV+WIND).astype(complex);args=(Z[0],C[0],w[0],off[0],lim[0],co[0]);f,s,k,mn,mx,ok=recover_seed(d,inj,*args);assert ok and f>0 and flow(s+inj,*args)[0]
