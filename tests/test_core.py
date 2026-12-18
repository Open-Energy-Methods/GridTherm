from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp
from gridtherm.data import load,verify,event_labels,energised,metrics,canonical
from gridtherm.thermal import simulate,matrices,discretize
ROOT=Path(__file__).resolve().parents[1]/'data'/'raw'
P=np.array([.15,.12,.6,1.2,2.,18.])

@pytest.fixture(scope='module')
def datasets():return load(ROOT)

def test_checksums():assert sum(x['publisher_md5_verified'] for x in verify(ROOT).values())==3

def test_counts(datasets):
    a,c,t=datasets;assert (len(a),len(c),len(t))==(8592,8592,15841)
    assert a.index.equals(c.index)

def test_missing_kept(datasets):
    a,_,t=datasets;assert a.clamp_kn.isna().sum()==1162;assert t.lv_hot_c.isna().sum()==1

def test_transient_minute(datasets):
    _,_,t=datasets;assert (t.index.to_series().diff().dropna()==pd.Timedelta(minutes=1)).all()

def test_events(datasets):
    _,_,t=datasets;e=event_labels(t);assert len(e)==8;assert np.all(np.diff(e.elapsed_h)>0)
    assert list(e[e.basis.str.startswith('Fig')].event)==['O1','O4']
    h=np.array([0.,20.,40.,100.,110.,150.,200.,240.,260.]);nom=energised(h,e);alt=energised(h,e,o8_on=True);assert nom[-1]==0 and alt[-1]==1;assert np.array_equal(nom[:-1],alt[:-1])

@pytest.mark.parametrize('coupled',[False,True])
def test_stable_and_ambient_equilibrium(coupled):
    A,B=matrices(P,coupled);assert np.all(np.linalg.eigvals(A)<0)
    np.testing.assert_allclose(A@np.array([12.,12.])+B@np.array([12.,0.,0.]),0,atol=1e-12)
    u=np.tile([12.,0.,0.],(50,1));np.testing.assert_allclose(simulate(P,u,[12,12],.2,coupled),12.,atol=1e-11)

@pytest.mark.parametrize('coupled',[False,True])
def test_exact_against_scipy(coupled):
    A,B=matrices(P,coupled);u=np.tile([4.,1.,.16],(101,1));dt=.1;x0=[18.,10.]
    ref=solve_ivp(lambda t,x:A@x+B@u[0],(0,10),x0,t_eval=np.arange(101)*dt,rtol=1e-11,atol=1e-12).y.T
    np.testing.assert_allclose(simulate(P,u,x0,dt,coupled),ref,atol=1e-8,rtol=1e-9)

@pytest.mark.parametrize('coupled',[False,True])
def test_piecewise_and_no_lookahead(coupled):
    A,B=matrices(P,coupled);u=np.array([[5.,0.,0.],[8.,1.,.2],[15.,0.,0.],[20.,1.,.5]])
    Ad,Bd=discretize(A,B,.25);x=[np.array([4.,3.])]
    for uk in u[:-1]:x.append(Ad@x[-1]+Bd@uk)
    np.testing.assert_allclose(simulate(P,u,x[0],.25,coupled),x,atol=1e-11)
    u[-1]=0;np.testing.assert_allclose(simulate(P,u,x[0],.25,coupled),x,atol=1e-11)

def test_heat_balance_coupled():
    # Choose arbitrary oil heat capacity 1; winding capacity b/c then reciprocal exchange cancels.
    a,b,c,g0,g1,g2=P;A,B=matrices(P,True);x=np.array([20.,30.]);u=np.array([10.,1.,.25]);C=np.array([1.,b/c]);d=A@x+B@u
    np.testing.assert_allclose(C@d,a*(u[0]-x[0])+g0*u[1]+g1*u[2]+(b/c)*g2*u[2])

def test_invalid_parameters():
    with pytest.raises(ValueError):matrices([0,1,1,1,1,1])

def test_metric_masks():assert metrics([1,4,0],[1,np.nan,2])=={'n':2,'rmse':np.sqrt(2),'mae':1.,'bias':-1.}

def test_bad_schema():
    with pytest.raises(ValueError):canonical(pd.DataFrame({'Timestamp':['2024-01-01'],'x':[0]}),['y'],['z'])
