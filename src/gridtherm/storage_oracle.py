"""Perfect-information copperplate storage LP; not an AC or causal controller."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

def solve(net, power, energy, eta=.95, initial=0., terminal=0.):
    """Hourly MW net demand (negative = surplus); MWh state; no grid charging.

    Objective: minimise unserved energy.
    Fixed initial and terminal SOC. Surplus can be curtailed freely.
    """
    net=np.asarray(net,dtype=float)
    if net.ndim!=1 or not len(net) or not np.isfinite(net).all(): raise ValueError('invalid net demand')
    if not np.isfinite([power,energy,eta,initial,terminal]).all() or min(power,energy,initial,terminal)<0 or not 0<eta<=1 or max(initial,terminal)>energy: raise ValueError('invalid storage')
    n=len(net); deficit=np.maximum(net,0); surplus=np.maximum(-net,0)
    # charge, discharge, end-of-hour SOC
    A=lil_matrix((n+1,3*n)); b=np.zeros(n+1); b[0]=initial
    for t in range(n):
        A[t,t]=-eta; A[t,n+t]=1/eta; A[t,2*n+t]=1
        if t: A[t,2*n+t-1]=-1
    A[n,3*n-1]=1; b[n]=terminal
    bounds=[(0,x) for x in np.minimum(power,surplus)]+[(0,x) for x in np.minimum(power,deficit)]+[(0,energy)]*n
    c=np.r_[np.zeros(n),-np.ones(n),np.zeros(n)]
    r=linprog(c,A_eq=A.tocsr(),b_eq=b,bounds=bounds,method='highs')
    if not r.success: raise ValueError(r.message)
    charge,discharge,soc=r.x.reshape(3,n)
    return dict(charge=charge,discharge=discharge,soc=soc,unserved=deficit-discharge,eens=float((deficit-discharge).sum()))
