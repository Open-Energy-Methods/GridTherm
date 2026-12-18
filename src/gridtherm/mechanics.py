"""Linear elastic spring network in SI units, incremental equilibrium.
Generic reproduction of Bærug et al. Eq. 15–18, not their geometry.
Positive tension; thermal extension alpha*L*dT for alpha in 1/K.
"""
import numpy as np

def spring_response(incidence,stiffness,free_extension,anchor=0):
    B=np.asarray(incidence,float);k=np.asarray(stiffness,float);d=np.asarray(free_extension,float)
    if B.ndim!=2 or B.shape[1]!=len(k) or d.shape!=k.shape or np.any(k<=0) or not np.isfinite(np.r_[B.ravel(),k,d]).all():raise ValueError('invalid spring inputs')
    if not np.all(np.sum(B==1,axis=0)==1) or not np.all(np.sum(B==-1,axis=0)==1) or not np.all(np.isin(B,[-1,0,1])):raise ValueError('invalid incidence')
    keep=np.delete(np.arange(B.shape[0]),anchor);M=B[keep];x=np.zeros(B.shape[0]);x[keep]=np.linalg.solve((M*k)@M.T,M@(k*d));f=k*(B.T@x-d)
    return x,f
