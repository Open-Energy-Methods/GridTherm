"""Causal hourly copperplate MPC; forecasts are supplied by the caller."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


def action(forecast, power, energy, soc, eta=.95, reserve_value=.5):
    """ENS objective with bounded terminal energy credit.

    Current net demand must be observed; subsequent values are forecasts.
    Terminal credit is in MWh ENS per MWh stored, not a hard target.
    """
    f=np.asarray(forecast,dtype=float)
    if f.ndim!=1 or not len(f) or not np.isfinite(f).all():
        raise ValueError('invalid forecast')
    if not np.isfinite([power,energy,soc,eta,reserve_value]).all() or min(power,energy,soc,reserve_value)<0 or soc>energy or not 0<eta<=1 or reserve_value>=eta:
        raise ValueError('invalid storage or reserve credit')
    n=len(f); A=lil_matrix((n,3*n)); b=np.zeros(n); b[0]=soc
    for t in range(n):
        A[t,t]=-eta; A[t,n+t]=1/eta; A[t,2*n+t]=1
        if t: A[t,2*n+t-1]=-1
    bounds=[(0,x) for x in np.minimum(power,np.maximum(-f,0))]+[(0,x) for x in np.minimum(power,np.maximum(f,0))]+[(0,energy)]*n
    c=np.r_[np.zeros(n),-np.ones(n),np.zeros(n)]; c[-1]=-reserve_value
    r=linprog(c,A_eq=A.tocsr(),b_eq=b,bounds=bounds,method='highs')
    if not r.success: raise RuntimeError(r.message)
    return float(r.x[0]),float(r.x[n])


def replay(net, forecaster, power, energy, horizon=24, eta=.95, initial=0., reserve_value=.5):
    """Forecaster receives only observed prefix and requested horizon.

    Final SOC is not forced; matched free-terminal oracle bounds the policy.
    """
    net=np.asarray(net,dtype=float)
    if net.ndim!=1 or not len(net) or not np.isfinite(net).all() or not isinstance(horizon,int) or horizon<1: raise ValueError('invalid replay')
    soc=initial; rows=[]
    for t,obs in enumerate(net):
        h=min(horizon,len(net)-t)
        f=np.asarray(forecaster(net[:t+1].copy(),h),dtype=float)
        if f.shape!=(h,) or not np.isfinite(f).all() or f[0]!=obs: raise ValueError('forecast must start with observation')
        c,d=action(f,power,energy,soc,eta,reserve_value if t<len(net)-1 else 0.)
        soc=float(np.clip(soc+eta*c-d/eta,0,energy))
        rows.append((c,d,soc,max(obs,0)-d))
    c,d,s,u=np.array(rows).T
    return dict(charge=c,discharge=d,soc=s,unserved=u,eens=float(u.sum()),lole=int((u>1e-8).sum()))


def persistence(history,horizon):
    return np.full(horizon,history[-1])


def seasonal(history,horizon):
    """24-hour lag with persistence fallback, recursively repeated."""
    return np.array([history[-1] if k==0 or len(history)<24 else history[-25+((k-1)%24+1)] for k in range(horizon)])
