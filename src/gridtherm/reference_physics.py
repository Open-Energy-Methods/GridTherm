"""Parameterized equations inspired by Bærug et al. (2026), DOI 10.1109/TPWRD.2026.3706135.
No device-specific defaults. SI units: W, J/K, seconds, kelvin differences.
Caller supplies manufacturer data and oil-property correlations. Signed convection
is an explicit extension for reverse gradients; this is not an exact reproduction.
"""
import numpy as np

def winding_loss(load,dc_rated,eddy_rated,correction):
    if load<0 or min(dc_rated,eddy_rated)<0 or correction<=0:raise ValueError('invalid loss input')
    return load**2*(dc_rated*correction+eddy_rated/correction)

def onan_rejection(delta,rated_delta,rated_loss):
    if min(rated_delta,rated_loss)<=0:raise ValueError('positive rated values required')
    return rated_loss*np.sign(delta)*(abs(delta)/rated_delta)**1.25

def winding_convection(delta,rated_delta,rated_loss,viscosity_ratio):
    if min(rated_delta,rated_loss,viscosity_ratio)<=0:raise ValueError('positive rated values required')
    return rated_loss*np.sign(delta)*(abs(delta)/rated_delta)**1.25/viscosity_ratio**.25

def vertical_plate_nusselt(ra,pr):
    if ra<0 or pr<=0:raise ValueError('invalid dimensionless numbers')
    return (.825+.387*ra**(1/6)/(1+(.492/pr)**(9/16))**(4/9))**2

def four_state_rhs(temperatures,capacities,losses,ambient,oil_rejection,solid_to_oil):
    """States average oil, HV, LV, core. heat-flow functions return signed W."""
    T,C,P=map(lambda x:np.asarray(x,float),(temperatures,capacities,losses))
    if T.shape!=(4,) or C.shape!=(4,) or P.shape!=(3,) or np.any(C<=0) or np.any(P<0):raise ValueError('invalid network inputs')
    q=np.array([fn(T[i+1],T[0]) for i,fn in enumerate(solid_to_oil)])
    return np.r_[q.sum()-oil_rejection(T[0],ambient),P-q]/C

def oil_observations(average,rejection,rated_loss,rated_gradient):
    if rated_loss<=0 or rated_gradient<0 or rejection<0:raise ValueError('observation formula valid for nonnegative heat rejection')
    d=.5*rated_gradient*(rejection/rated_loss)**.25
    return average+d,average-d
