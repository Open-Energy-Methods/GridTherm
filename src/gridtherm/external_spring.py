"""Compare unmodified upstream numerical modules; optional fuzzy lookup unavailable.
Run with path to extracted upstream src/dynaspring. No fake numerical implementations.
"""
import sys, types, importlib, pathlib, hashlib
import numpy as np
import pandas as pd
from .mechanics import spring_response

def load_core(path):
    p=pathlib.Path(path).resolve()
    pkg=types.ModuleType('dynaspring');pkg.__path__=[str(p)];sys.modules['dynaspring']=pkg
    try: import thefuzz.process
    except ImportError:
        f=types.ModuleType('thefuzz');f.__path__=[];pr=types.ModuleType('thefuzz.process')
        def unavailable(*a,**k): raise ImportError('Optional fuzzy matching dependency unavailable')
        pr.extractOne=unavailable;f.process=pr;sys.modules['thefuzz']=f;sys.modules['thefuzz.process']=pr
    return importlib.import_module('dynaspring.component').ThermalComponent,importlib.import_module('dynaspring.springsystem').SpringSystem

def compare(nodes,A,L,E,alpha,dt,classes):
    TC,SS=classes
    components={str(i):TC(A=a,L0=l,E=e,T0=20,alpha=al) for i,(a,l,e,al) in enumerate(zip(A,L,E,alpha))}
    ss=SS(nodes,components);x0=ss.x.copy();f0=ss.Fs.copy()
    for comp,d in zip(components.values(),dt):comp.T=20+d
    x,f=spring_response(ss.B,ss.k*1e6,L*1e-3*alpha*1e-6*dt)
    return np.max(abs(x-(ss.x-x0)*1e-3)),np.max(abs(f+(ss.Fs-f0)*1e3)),np.max(abs(ss.B@f))

def run(path,out):
    classes=load_core(path);rng=np.random.default_rng(42);rows=[]
    for j in range(100):
        nodes=[(0,1),(1,2),(2,3),(3,4),(0,2),(1,4),(0,4)];pos=np.r_[0,np.cumsum(rng.uniform(20,100,4))];L=np.array([pos[b]-pos[a] for a,b in nodes]);A=rng.uniform(10,200,len(nodes));E=rng.uniform(10,220,len(nodes));alpha=rng.uniform(5,25,len(nodes));dt=rng.uniform(-30,60,len(nodes))
        rows.append(('random',j,*compare(nodes,A,L,E,alpha,dt,classes)))
    p=pathlib.Path(path).parents[1]/'input/example/example-temperature-data.csv'
    for j,r in pd.read_csv(p).iterrows():
        rows.append(('upstream_example',j,*compare([(0,2),(0,1),(1,2)],np.array([200,10,10]),np.array([100,70,30]),np.full(3,210),np.full(3,13.1),np.array([r.bigspring,r.groupA,r.groupA])-20,classes)))
    d=pd.DataFrame(rows,columns=['case','id','max_displacement_error_m','max_force_error_N','max_equilibrium_residual_N']);d.to_csv(out,index=False);print(d.groupby('case').agg(['count','max']).to_string());assert d.max_force_error_N.max()<1e-6
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
