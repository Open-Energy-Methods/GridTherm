"""Published loading-guide equations, not a standard compliance or device rating claim.
Gao et al. 2017, DOI 10.1049/iet-gtd.2016.0722, eqs 2–6, table 2.
Alliander online model description: three-state exponential recursion.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
@dataclass(frozen=True)
class Params:
    oil_rise:float=60.; loss_ratio:float=8.67; gradient:float=16.4; hot_factor:float=1.1; x:float=.8; y:float=1.6; k11:float=1.; k21:float=1.; k22:float=2.; tau_o:float=180.; tau_w:float=4.
    def rates(self):return 1/np.array([self.k11*self.tau_o,self.k22*self.tau_w,self.tau_o/self.k22])
    def steady(self,K,ambient):
        g=self.hot_factor*self.gradient*K**self.y
        return np.array([ambient+self.oil_rise*((1+self.loss_ratio*K*K)/(1+self.loss_ratio))**self.x,self.k21*g,(self.k21-1)*g])

def exact_step(state,K,ambient,dt,p):
    if K<0 or dt<0:raise ValueError('invalid load/time')
    eq=p.steady(K,ambient);return eq+(np.asarray(state)-eq)*np.exp(-dt*p.rates())

def simulate(K,ambient,dt,p,initial=None,alignment='right'):
    K=np.asarray(K);ambient=np.asarray(ambient);s=np.empty((len(K),3));s[0]=[ambient[0],0,0] if initial is None else initial
    for i in range(1,len(K)):
        k=i if alignment=='right' else i-1;s[i]=exact_step(s[i-1],K[k],ambient[k],dt,p)
    return np.c_[s[:,0],s[:,0]+s[:,1]-s[:,2]],s

def audit():
    rng=np.random.default_rng(42);rows=[];p=Params()
    for i in range(100):
        # Gao's published example parameters; synthetic step conditions, not measurements.
        K=rng.uniform(0,1.3);a=rng.uniform(-10,30);dt=rng.uniform(.1,180);s=p.steady(rng.uniform(0,1.3),rng.uniform(-10,30));ref=solve_ivp(lambda t,z:p.rates()*(p.steady(K,a)-z),[0,dt],s,rtol=1e-10,atol=1e-10,method='DOP853').y[:,-1];actual=exact_step(s,K,a,dt,p);rows.append(dict(case=i,load_pu=K,ambient_c=a,step_minutes=dt,max_state_error_K=np.max(abs(actual-ref))))
    return pd.DataFrame(rows)

def external():
    """Optional actual upstream execution; never silently substitutes local equations."""
    from importlib.metadata import version
    from transformer_thermal_model.model import Model
    from transformer_thermal_model.schemas import UserTransformerSpecifications,InputProfile
    from transformer_thermal_model.transformer import DistributionTransformer
    idx=pd.date_range('2000-01-01',periods=193,freq='5min');cases={'constant':np.full(len(idx),.6),'step':np.where(np.arange(len(idx))<96,.3,1.),'cyclic':.65+.25*np.sin(np.arange(len(idx))/10)};rows=[]
    for name,K in cases.items():
        ambient=np.full(len(idx),20.);spec=UserTransformerSpecifications(load_loss=5200,no_load_loss=800,nom_load_sec_side=900,amb_temp_surcharge=10)
        tr=DistributionTransformer(user_specs=spec);sp=tr.specs;p=Params(oil_rise=sp.top_oil_temp_rise,loss_ratio=sp.load_loss/sp.no_load_loss,gradient=sp.winding_oil_gradient,hot_factor=sp.hot_spot_fac,x=sp.oil_exp_x,y=sp.winding_exp_y,k11=sp.oil_const_k11,k21=sp.winding_const_k21,k22=sp.winding_const_k22,tau_o=sp.time_const_oil,tau_w=sp.time_const_windings)
        prof=InputProfile.create(datetime_index=idx,load_profile=pd.Series(K*900,index=idx),ambient_temperature_profile=pd.Series(ambient,index=idx));res=Model(temperature_profile=prof,transformer=tr).run();ref=np.c_[np.asarray(res.top_oil_temp_profile),np.asarray(res.hot_spot_temp_profile)];pred,_=simulate(K,ambient+10,5,p);err=np.abs(pred-ref);rows.append(dict(case=name,version=version('transformer-thermal-model'),max_top_oil_error_K=err[:,0].max(),max_hotspot_error_K=err[:,1].max(),pass_tolerance_1e_5=bool(err.max()<1e-5)))
    return pd.DataFrame(rows)

if __name__=='__main__':
    import sys
    d=audit();d.to_csv('results/v042/loading_guide_ode_audit.csv',index=False);print('Gao equation benchmark maximum error:',d.max_state_error_K.max());assert d.max_state_error_K.max()<1e-6
    if '--external' in sys.argv:
        d=external();d.to_csv('results/v042/alliander_comparison.csv',index=False);print(d.to_string(index=False));assert d.pass_tolerance_1e_5.all()
