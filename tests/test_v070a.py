import numpy as np
from gridtherm.cigre_dispatch_qualification import select70,simulate70,trajectory,matrices,DEMAND,PV,WIND,flow,simulate69,ETA,SMAX

def test_legacy_policy_equivalence():
    a,d,r,codes,_,_=trajectory(0,'shared_weather',48,24);args=(a,d,r,*matrices(codes),True,True,np.array([4,9]),24,0.,0,0.,True,True)
    old,s=simulate69(*args);new,t=simulate70(*args,False)
    assert np.allclose(old,new[:,:18],rtol=0,atol=1e-10) and np.allclose(s,t,rtol=0,atol=1e-10)

def test_recovery_and_fallback():
    _,Z,C,w,off,lim,co,av=matrices(np.array([0]));d=DEMAND*1.1;inj=-(PV+WIND).astype(complex);args=(Z[0],C[0],w[0],off[0],lim[0],co[0]);old=select70(d,inj,*args,True,False);new=select70(d,inj,*args,True,True)
    assert not old[5] and new[5] and new[6:]==(1,1) and flow(new[1]+inj,*args)[0]
    assert not select70(np.zeros(14,complex),inj,*args,True,True)[5]

def test_blackout():
    n=4;codes=np.full(n,3);o,s=simulate70(np.full(n,18.),np.tile(DEMAND,(n,1)),np.tile(PV+WIND,(n,1)),*matrices(codes),True,True,np.array([4,9]),0,0.,0,0.,True,True,True)
    assert np.allclose(o[:,0],DEMAND.real.sum()) and not np.any(s) and not np.any(o[:,5:9]) and not o[:,9].any()

def test_chronological_recovery():
    n=24;codes=np.zeros(n,np.int64);args=(np.full(n,18.),np.tile(DEMAND*1.1,(n,1)),np.tile(PV+WIND,(n,1)),*matrices(codes),True,True,np.array([4,9]),0,0.,0,0.,True,True)
    old,s=simulate70(*args,False);new,t=simulate70(*args,True)
    assert not new[:,9].any() and new[:,19].sum()>0 and new[:,5].sum()>old[:,5].sum()
    assert np.max(abs(np.diff(np.r_[0.,new[:,8]])-ETA*new[:,6]+new[:,7]/ETA))<1e-9 and new[:,17].max()<=SMAX+1e-9

def test_causal_mpc_forecast():
    from gridtherm.cigre_der import inputs,forecast
    d,g,t,a,_=inputs('cold','T1');x=forecast(d,g,t,a,24,27);d[25:]*=2;g[25:]*=0;a[25:]+=100;y=forecast(d,g,t,a,24,27)
    for i in (0,1,3):assert np.array_equal(x[i],y[i])
    assert x[2]==y[2]
