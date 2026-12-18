"""Positive linear thermal networks under piecewise constant inputs.
Rates in h^-1, gains in K/h per normalised input. No claim of identified physical C or R.
"""
import numpy as np
from scipy.linalg import expm
from scipy.signal import lfilter

def matrices(params, coupled=True):
    p=np.asarray(params,dtype=float)
    if not np.all(np.isfinite(p)) or np.any(p<=0):
        raise ValueError('Thermal coefficients must be finite and positive')
    if coupled:
        a,b,c,g0,g1,g2=p
        A=np.array([[-a-b,b],[c,-c]])
        B=np.array([[a,g0,g1],[0.,0.,g2]])
    else:
        a,c,g0,g1,g3,g2=p
        A=np.diag([-a,-c]); B=np.array([[a,g0,g1],[c,g3,g2]])
    return A,B

def discretize(A,B,dt):
    if dt<=0 or not np.isfinite(dt): raise ValueError('dt must be positive')
    n,m=B.shape
    M=np.zeros((n+m,n+m));M[:n,:n]=A;M[:n,n:]=B
    E=expm(M*dt)
    return E[:n,:n],E[:n,n:]

def simulate(params,u,x0,dt,coupled=True):
    """Exact ZOH integration using stable modal recurrences; x[k] uses u[k-1]."""
    A,B=matrices(params,coupled)
    Ad,Bd=discretize(A,B,dt)
    eig,V=np.linalg.eig(Ad); W=np.linalg.inv(V)
    f=(np.asarray(u)[:-1]@Bd.T)@W.T
    x=np.empty((len(u),2));x[0]=x0
    z0=W@x0
    z=np.empty((len(u),2));z[0]=z0
    for i,r in enumerate(eig):
        z[1:,i],_=lfilter([1.],[1.,-r],f[:,i],zi=[r*z0[i]])
    x[:]=z@V.T
    return x
