import numpy as np
from gridtherm.cigre_reliability import *
from gridtherm.cigre_capacity_pilot import crossing
from gridtherm.cigre_study import thermal_step

def test_matched_stationary():
    p,m,mar=transitions();assert np.allclose(p.sum(-1),1) and np.allclose(m.sum(-1),1)
    for j in range(17):
        pi=stationary(m[j]);assert abs(pi[1]-mar[j,0])<1e-12 and abs(pi[0]*m[j,0,1]-mar[j,1])<1e-12

def test_matched_trajectory():
    a,d,r,c,w,down=trajectory(2,MODES[0],48,24);b,e,s,z,x,f=trajectory(2,MODES[2],48,24);assert np.array_equal(a,b) and np.array_equal(d,e) and np.array_equal(r,s) and np.array_equal(w,x);assert down.shape==(72,17)

def test_failed_tie_not_closed():
    t=topology(1|(1<<16));assert not t.transformers[0] and t.ties==(True,True,False) and 14 in t.failed_lines

def test_blackout():
    top=topology(3);assert not circuit(top).ids.size
    code=np.full(24,3);m=matrices(code);a=np.full(24,18.);d=np.tile(DEMAND,(24,1));r=np.tile(PV+WIND,(24,1));o,s=simulate(a,d,r,*m,True,True,np.array([4,9]),0,0.,0,0.,True);assert np.allclose(o[:,0],DEMAND.real.sum()) and not np.any(s) and not np.any(o[:,5:10])

def test_fast_flow_agrees():
    code=1|(1<<3);m=matrices(np.array([code]));idx,Z,C,w,off,lim,co,av=m;load=DEMAND*.4*co[0];ok,k,mn,mx,v=flow(load,Z[0],C[0],w[0],off[0],lim[0],co[0]);r=solve(load,topology(code));assert r['ok'] and max(abs(k-r['current']))<1e-8 and max(abs(v[co[0]]-r['v'][1:][co[0]]),default=0)<1e-8

def test_thermal_consistency():
    for on in (True,False):
        o,g,oo,hh=thermal(65.,12.,1.1,25.,on);s,p,q=thermal_step(np.array([65.,12.]),1.1,25.,on);assert np.allclose([o,g,oo,hh],[*s,p,q],atol=1e-10)

def test_thermal_cap():
    k=cap(90.,18.,35.,True,True);_,_,o,h=thermal(90.,18.,k,35.,True);assert o<=95 and h<=110 and 0<=k<=1.3

def test_proportional_vs_priority():
    m=matrices(np.array([0]));idx,Z,C,w,off,lim,co,av=m;d=DEMAND*1.1;inj=np.zeros(14,complex);a=allocation(d,inj,Z[0],C[0],w[0],off[0],lim[0],co[0],False);b=allocation(d,inj,Z[0],C[0],w[0],off[0],lim[0],co[0],True);assert a[-1] and b[-1] and b[0]>=a[0]-1e-10;assert np.all(b[1].real<=d.real+1e-9)

def test_chronological_energy_balance():
    out,s,meta,r=run(0,'shared_weather','storage_original',48,24,refine=True);assert not r['violations'];assert np.max(abs(np.diff(out[:,8])-ETA*out[1:,6]+out[1:,7]/ETA))<1e-10;assert not np.any((out[:,6]>1e-8)&(out[:,7]>1e-8))

def test_crossing_no_extrapolation():
    assert crossing([0,1,2],[0,2,4],3,True)==(1.5,'interpolated');assert crossing([0,1],[1,2],3,True)[1]=='unbracketed';assert crossing([0,1,2],[4,2,3],2,False)[1]=='nonmonotone'
