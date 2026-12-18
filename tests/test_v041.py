import numpy as np
from gridtherm.bayes_force import whiten

def test_whitening_covariance():
    h=np.array([0.,1.,3.,4.]);phi=.8;ratio=.3;K=ratio/(1-phi**2)*phi**abs(h[:,None]-h[None,:])+np.eye(4);z=np.array([[1.,2.],[3.,1.],[2.,4.],[1.,0.]])
    w,ld=whiten(z,h,phi,ratio,np.ones(4,dtype=np.bool_));assert np.allclose(w.T@w,z.T@np.linalg.solve(K,z));assert np.isclose(ld,np.linalg.slogdet(K)[1])

def test_missing_whitening():
    h=np.arange(5,dtype=float);z=np.arange(10,dtype=float).reshape(5,2);obs=np.array([True,False,True,False,True]);a,ld=whiten(z,h,.9,.2,obs);b,ld2=whiten(z[obs],h[obs],.9,.2,np.ones(3,dtype=np.bool_));assert np.allclose(a[obs],b);assert np.isclose(ld,ld2)
