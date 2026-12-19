import numpy as np
import pytest
from gridtherm.cigre_mv import DEMAND,Topology,circuit,solve,dispatch,check,BASE_MVA
from gridtherm.cigre_study import TOPOLOGIES,RADIUS,thermal_step
from gridtherm.cigre_opf import realmap,center,centered_bounds,centered_step,adaptive,nonlinear
from gridtherm.cigre_horizon import plan,optimise,replay_plan
from gridtherm.cigre_opf_study import random_audit,inputs

def test_realmap():
    rng=np.random.default_rng(66);K=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4));z=rng.normal(size=4)+1j*rng.normal(size=4);y=z-K@z.conj();assert np.allclose(realmap(K)@np.r_[z.real,z.imag],np.r_[y.real,y.imag])

def test_center_voltage_sensitivity():
    top=Topology();f,_=dispatch(DEMAND,top,RADIUS);f*=.8;z=center(DEMAND,top,f);delta=np.linspace(-.5,.5,14)*1e-5;new=solve(DEMAND*(f+delta),top);actual=new['v'][z.ids]/z.v-1;assert max(abs(actual-z.linear@delta))<1e-10

def test_center_current_sensitivity():
    top=TOPOLOGIES['meshed'];f,_=dispatch(DEMAND,top,RADIUS);f*=.7;z=center(DEMAND,top,f);delta=np.linspace(-.5,.5,14)*1e-5;new=solve(DEMAND*(f+delta),top);actual=circuit(top).C@new['v']-z.i;assert max(abs(actual-z.ilinear@delta))<1e-10

def test_remainder_enclosure():
    top=Topology();f,_=dispatch(DEMAND,top,RADIUS);f*=.8;z=center(DEMAND,top,f);g,_,ok=centered_step(DEMAND,top,f,.025,z=z);assert ok;delta=g-f;v=solve(DEMAND*g,top)['v'];e=v[z.ids]/z.v-1;r=.025;rem=(abs(z.d*delta)*r+abs(z.s0)*r*r)/(1-r);assert np.all(abs(e-z.linear@delta)<=z.gain@rem+abs(z.offset)+1e-10);assert np.all(abs(circuit(top).C@v-z.i-z.ilinear@delta)<=z.igain@rem+abs(z.ioffset)+1e-10)

def test_center_radius_reject():
    f,_=dispatch(DEMAND);z=center(DEMAND,Topology(),f)
    with pytest.raises(ValueError):centered_bounds(z,.5,circuit().limit)

def test_meshed_recovery():
    f,m=adaptive(DEMAND,TOPOLOGIES['meshed']);assert DEMAND.real@f>DEMAND.real.sum()-1e-6 and m['steps']>0

def test_stock_local_reference():
    g,_=adaptive(DEMAND,Topology());h,m=nonlinear(DEMAND,Topology(),start=g);assert m['accepted'] and DEMAND.real@h>=DEMAND.real@g-1e-8 and DEMAND.real@(h-g)<.01

def test_blackout():
    top=TOPOLOGIES['blackout'];f,m=adaptive(DEMAND,top);g,n=nonlinear(DEMAND,top,start=f);assert not f.any() and not g.any()

def test_adaptive_restoration():
    for key in ('T1_restore','T2_restore','line_2_restore'):
        t=TOPOLOGIES[key];f,_=dispatch(DEMAND,t,RADIUS);g,_=adaptive(DEMAND,t);assert DEMAND.real@g>=DEMAND.real@f-1e-7 and not check(DEMAND*g,t)[1]

def test_sampled_certificate():
    a=random_audit(2);assert a.accepted.sum()>0 and not a.failed.any()

def test_horizon_seed_and_refinement():
    d,t,a,s=inputs('hot','none');d,t,a=d[16:19],t[16:19],a[16:19];f,k=plan(d,t,a,s);g,j,m=optimise(d,t,a,s);assert np.sum(d.real*g)>=np.sum(d.real*f)-1e-6;assert replay_plan(d,t,a,s,g,j)[0].shape==(2,2)

def test_horizon_topology_change():
    d,t,a,s=inputs('hot','T1');d,t,a=d[26:30],t[26:30],a[26:30];f,k,m=optimise(d,t,a,s);assert np.all(k[2:,0]==0);replay_plan(d,t,a,s,f,k)

def test_horizon_blackout():
    d=np.array([DEMAND,DEMAND]);t=[TOPOLOGIES['blackout']]*2;a=np.array([20.,20.]);s=np.tile([50.,10.],(2,1));f,k,m=optimise(d,t,a,s);assert not f.any() and not k.any();replay_plan(d,t,a,s,f,k)

def test_guarded_cap_at_thermal_boundary():
    from gridtherm.cigre_opf_study import guarded_cap
    from gridtherm.cigre_study import cap
    state=np.array([89.,19.]);a=36.;k=guarded_cap(state,a,True);assert 0<k<=cap(state,a,True,True);end,oil,hot=thermal_step(state,k+1e-7,a,True);assert hot<=110 and oil<=95
