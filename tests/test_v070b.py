import numpy as np
import pandas as pd
from itertools import product
from gridtherm.cigre_chronological_is import backward,draw_path,path_model,trajectory_is,stratified
from gridtherm.cigre_chronological_review import forward_exact

def test_forward_backward_bruteforce():
    P=np.array([[.8,.2],[.4,.6]]);e=np.array([False,True]);pi=np.array([.7,.3]);hours=4;warm=2;k=2;n=hours+warm
    p=m=tail=second=0.
    for x in product(range(2),repeat=n):
        mass=pi[x[0]]*np.prod([P[a,b] for a,b in zip(x,x[1:])]);c=sum(e[list(x[warm:])]);p+=mass*(c>=k);m+=mass*c;tail+=mass*c*(c>=k);second+=mass*c*c
    H=backward(P,e,hours,warm,k);f=forward_exact(P,e,pi,hours,warm,k)
    assert np.allclose([pi@H[0,k],f['p'],f['count_mean'],f['tail_count_mean'],f['count_var'],f['mass']],[p,p,m,tail,second-m*m,1],atol=1e-12)

def test_conditional_path_and_lr():
    P,e,pi=path_model();hours=96;warm=24;k=2;H=backward(P,e,hours,warm,k);p=pi@H[0,k];rng=np.random.default_rng(42)
    for stratum in (-1,0,1):
        for i in range(10):
            x,lr=draw_path(P,e,pi,H,warm,k,rng.random(hours+warm),stratum);assert x[0] in (0,4)
            if stratum>=0:assert (e[x[warm:]].sum()>=k)==bool(stratum)
            assert np.isclose(lr,np.log([1-p,p,1][stratum]),atol=1e-10)

def test_warmup_exclusion():
    P=np.eye(2);e=np.array([False,True]);pi=np.array([0.,1.]);H=backward(P,e,3,7,3);assert H[0,3,1]==1 and H[0,3,0]==0
    assert forward_exact(P,e,pi,3,7,3)['count_mean']==3

def test_full_trajectory_conditional_law():
    for st in (0,1):
        a,d,r,c,down,p,lr,count=trajectory_is(0,st,2,96,24);assert len(a)==120 and d.shape==(120,14) and down.shape==(120,17)
        assert np.array_equal(c,down.astype(np.int64)@(1<<np.arange(17))) and not down[0].any()
        assert count==down[24:,:2].all(1).sum() and (count>=2)==bool(st)
        assert np.isclose(np.exp(lr),p if st else 1-p,atol=1e-10)

def test_stratified_weights_not_self_normalized():
    df=pd.DataFrame(dict(stratum=[0,0,1,1],p=[.1]*4,eens=[1.,3.,9.,11.]));s=stratified(df,('eens',)).iloc[0]
    assert np.isclose(s.estimate,2.8) and np.isclose(s.se,np.sqrt(.9**2+.1**2))
