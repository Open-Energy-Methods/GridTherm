import numpy as np
import pytest
from gridtherm.rts_adequacy import copt
from gridtherm.rts_capacity_qualification import risk,risk_function,root,integer_bracket,calculate
from gridtherm.cigre_capacity_qualification import backup_risk,simulate_capacity
from gridtherm.cigre_reliability_refine import trajectory,matrices,simulate69
from gridtherm.cigre_capacity_analysis import paired_cross

def test_exact_risk_enumeration():
    p=np.array([.1,.2,.3,.4]); d=np.array([-2.,0.,.1,1.,2.,3.,5.5]);gap=np.maximum(d[:,None]-np.arange(len(p)),0)
    np.testing.assert_allclose(risk(d,p),[(gap*p).sum(),((gap>0)*p).sum()],atol=1e-14)

def test_firm_identity():
    p=copt(np.array([[0,500,450,50],[1,600,970,30]]));d=np.array([500.,900.,1200.,700.]);base=lambda x:risk(d+x,p);f=risk_function(d,p,'firm400',np.zeros(len(d)))
    assert root(lambda x:base(-x)[0],f(0)[0],False)==400
    assert root(lambda x:f(x)[0],base(0)[0],True)==400
    assert integer_bracket(lambda x:base(-x)[1],f(0)[1],False) is not None

def test_outage_and_profile_monotonicity():
    p=copt(np.array([[0,500,450,50],[1,600,970,30]]));d=np.array([500.,900.,1200.,700.]);w=np.array([0.,20.,80.,300.])
    for kind in ('firm400','outage400','wind400'):
        f=risk_function(d,p,kind,w);y=np.array([f(x) for x in range(0,401,5)])
        assert (np.diff(y,axis=0)>=-1e-10).all()
    assert risk_function(d,p,'outage400',w)(0)[0]==pytest.approx(.1*risk(d,p)[0]+.9*risk(d-400,p)[0])

def test_calculate_and_brackets():
    u=np.array([[0,500,450,50],[1,600,970,30],[2,400,960,40]])
    l=np.array([[400.,330.,410.],[500.,450.,520.],[600.,540.,420.]]);r=np.array([[100.,0.,20.],[0.,100.,20.],[70.,90.,80.]])
    df,cases=calculate(l,r,u,np.array([300.,500.,1500.]))
    assert len(df)==12 and len(cases)==36 and (df[['efc_mw','elcc_mw']].to_numpy()>=0).all() and (df[['efc_mw','elcc_mw']].to_numpy()<=400).all()
    assert (df[df.kind=='firm400'].efc_mw==400).all()

def test_backup_nested_and_connection():
    u=np.array([[2.,1.],[0.,4.],[1.,0.],[0.,0.]])
    vals=np.array([backup_risk(u,0,x) for x in np.linspace(0,3,20)])
    assert (np.diff(vals,axis=0)<=1e-10).all();assert vals[-1,0]==5
    assert backup_risk(u,0,3,np.array([False,True,True,True]))==(7.,2)

def test_paired_cross_and_negative_cases():
    x=np.array([0.,1.,2.]);v=np.array([[10.,6.,2.],[12.,8.,4.]]);t=np.array([6.,8.])
    a=paired_cross(x,v,t,False,draws=100);assert a['value_mw']==1 and a['valid_fraction']==1
    assert paired_cross(x,v,np.array([0.,0.]),False,draws=100)['status']=='unbracketed'
    v[:,1]=v[:,0]+1;assert paired_cross(x,v,t,False,draws=100)['status']=='nonmonotone'

def test_instrumentation_preserves_default_and_unmet():
    a,d,r,c,_,_=trajectory(1,'shared_weather',hours=24,warm=24);m=matrices(c);args=(a,d,r,*m,True,True,np.array([4,9]),24,0.,0,0.,True,True)
    old,s=simulate69(*args);new,z,u=simulate_capacity(*args,1.,3.,1.2)
    np.testing.assert_array_equal(new,old);np.testing.assert_array_equal(z,s);np.testing.assert_allclose(u.sum(1),new[:,0],atol=1e-8)
    assert not new[:,9].any() and np.min(u)>=0
