"""CIGRE MV no-DER case, reconstructed from pandapower v3.3.0 numeric tables.
Independent balanced AC pi-line/ideal phase-shifting transformer model, 25 MVA base.
Open-ended line charging is retained via exact elimination of the floating terminal.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.optimize import root, linprog

BASE_MVA=25.; SLACK=1.03+0j; VMIN=.95; VMAX=1.05
# End buses, km, cable flag, open terminal in stock case (-1 = both closed).
LINES=((1,2,2.82,1,-1),(2,3,4.42,1,-1),(3,4,.61,1,-1),(4,5,.56,1,-1),
 (5,6,1.54,1,-1),(7,8,1.67,1,-1),(8,9,.32,1,-1),(9,10,.77,1,-1),
 (10,11,.33,1,-1),(3,8,1.3,1,-1),(12,13,4.89,0,-1),(13,14,2.99,0,-1),
 (6,7,.24,1,1),(11,4,.49,1,1),(14,8,2.,0,1))
# Apparent MVA, power factor, bus. Separate residential and industrial entries.
LOADS=((1,15.3,.98),(3,.285,.97),(4,.445,.97),(5,.750,.97),(6,.565,.97),
 (8,.605,.97),(10,.490,.97),(11,.340,.97),(12,15.3,.98),(14,.215,.97),
 (1,5.1,.95),(3,.265,.85),(7,.090,.85),(9,.675,.85),(10,.080,.85),
 (12,5.28,.95),(13,.04,.85),(14,.390,.85))
DEMAND=np.zeros(14,complex)
for b,m,pf in LOADS: DEMAND[b-1]+=m*(pf+1j*np.sqrt(1-pf**2))
ANGLES=2*np.pi*np.arange(32)/32; COS=np.cos(np.pi/32)

@dataclass(frozen=True)
class Topology:
    transformers:tuple=(True,True)
    ties:tuple=(False,False,False) # S2, S3, S1 in that order
    failed_lines:tuple=() # indices, both ends disconnected

@dataclass
class Circuit:
    ids:np.ndarray
    Y:np.ndarray
    C:np.ndarray # terminal current rows, 2 per branch, transformer rows first
    limit:np.ndarray
    w:np.ndarray
    Z:np.ndarray
    labels:tuple

@lru_cache(None)
def circuit(top=Topology()):
    edges=[]
    for i,b in enumerate((1,12)):
        if top.transformers[i]: edges.append((0,b))
    for i,(a,b,_,_,op) in enumerate(LINES):
        if i not in top.failed_lines and (op<0 or top.ties[i-12]): edges.append((a,b))
    connected={0}
    for _ in range(15):
        for a,b in edges:
            if a in connected or b in connected: connected.update((a,b))
    ids=np.array(sorted(connected-{0}),dtype=int)
    Y=np.zeros((15,15),complex);C=np.zeros((34,15),complex);limits=[];labels=[]
    def stamp(a,b,block,idx):
        Y[np.ix_([a,b],[a,b])]+=block;C[2*idx:2*idx+2,[a,b]]=block
    for i,b in enumerate((1,12)):
        limits.extend((1.,1.));labels.extend((f'T{i+1}_hv',f'T{i+1}_lv'))
        if not top.transformers[i]:continue
        z=.0016+1j*np.sqrt(.1200107**2-.0016**2);y=1/z;t=np.exp(1j*np.pi/6)
        stamp(0,b,np.array([[y,-y/np.conj(t)],[-y/t,y]]),i)
    for i,(a,b,km,cable,op) in enumerate(LINES):
        r,x,cn,ka=(.501,.716,151.1749,.145) if cable else (.510,.366,10.09679,.195)
        zbase=20**2/BASE_MVA;y=1/(km*(r+1j*x)/zbase);sh=1j*2*np.pi*50*cn*1e-9*km*zbase/2
        lim=ka*np.sqrt(3)*20/BASE_MVA;limits.extend((lim,lim));labels.extend((f'L{i}_{a}',f'L{i}_{b}'))
        if i in top.failed_lines:continue
        if op>=0 and not top.ties[i-12]:
            # Floating terminal: I_open=0; retain driving-point shunt on live terminal.
            k=a if op==1 else b
            if k in connected:
                eq=y+sh-y*y/(y+sh);Y[k,k]+=eq;C[2*(i+2)+(1-op),k]=eq
        elif a in connected and b in connected:
            stamp(a,b,np.array([[y+sh,-y],[-y,y+sh]]),i+2)
    z=np.linalg.inv(Y[np.ix_(ids,ids)]) if len(ids) else np.empty((0,0),complex)
    w=-z@Y[ids,0]*SLACK
    return Circuit(ids,Y,C,np.asarray(limits),w,z,tuple(labels))


def solve(demand,top=Topology(),method='root'):
    c=circuit(top);s=np.asarray(demand,complex)/BASE_MVA
    if s.shape!=(14,) or not np.isfinite(s).all():raise ValueError('14 finite bus demands required')
    mask=np.ones(14,bool);mask[c.ids-1]=False
    if np.max(abs(s[mask]),initial=0)>1e-10:raise ValueError('nonzero demand at disconnected bus')
    n=len(c.ids);v=np.zeros(15,complex);v[0]=SLACK;ss=s[c.ids-1]
    def unpack(x):
        vv=v.copy();vv[c.ids]=x[:n]+1j*x[n:];return vv
    def residual(x):
        vv=unpack(x);e=(vv*np.conj(c.Y@vv))[c.ids]+ss;return np.r_[e.real,e.imag]
    if n:
        if method=='root':
            sol=root(residual,np.r_[c.w.real,c.w.imag],tol=1e-10);v=unpack(sol.x)
        elif method=='fixed':
            vv=c.w.copy()
            for i in range(2000):
                vn=c.w-c.Z@np.conj(ss/vv)
                if max(abs(vn-vv))<1e-13:vv=vn;break
                vv=vn
            v[c.ids]=vv
        else:raise ValueError('unknown method')
        err=float(max(abs(residual(np.r_[v[c.ids].real,v[c.ids].imag]))))
    else:err=0.
    cur=c.C@v;slack=v[0]*np.conj((c.Y@v)[0])*BASE_MVA
    # Ybus includes the shunt admittances; real loss and reactive absorption are net.
    absorption=np.sum(v*np.conj(c.Y@v))*BASE_MVA
    vm=np.full(15,np.nan);vm[0]=abs(v[0]);vm[c.ids]=abs(v[c.ids]);return dict(v=v,vm=vm,current=abs(cur),slack=slack,absorption=absorption,residual=err,ok=err<1e-8 and np.all(vm[c.ids]>.5),balance=abs(slack-s.sum()*BASE_MVA-absorption))


def bounds(demand,top=Topology(),radius=.15,limits=None):
    """Affine sufficient conditions A@fraction<=b. One fraction per original MV bus.
    Signed complex demands supported. Voltage disk centred on exact no-load voltage.
    Projection bounds use a circumscribed 32-sided magnitude approximation.
    """
    if not 0<radius<.5:raise ValueError('contraction radius must lie in (0, 0.5)')
    c=circuit(top);ids=c.ids;w=c.w;z=c.Z;d=np.asarray(demand,complex)/BASE_MVA
    if d.shape!=(14,) or not np.isfinite(d).all():raise ValueError('invalid demand')
    limits=c.limit if limits is None else np.asarray(limits)
    n=len(ids);s=d[ids-1];g=z/np.conj(w)[None,:];B=g/w[:,None]
    ucoef=-B*np.conj(s)[None,:];e=abs(ucoef)*radius/(1-radius)
    coef=[];rhs=[];kind=[]
    def add(a,b,k):
        a=np.atleast_2d(a);b=np.broadcast_to(b,(len(a),));full=np.zeros((len(a),14));full[:,ids-1]=a
        coef.extend(full);rhs.extend(b);kind.extend([k]*len(a))
    add(abs(ucoef),radius*(1-radius),'disk')
    add(-ucoef.real+e,1-VMIN/abs(w),'vmin')
    # Upper voltage via projection of normalized u; nonlinear error bounded in magnitude.
    for th in ANGLES:
        add(np.real(ucoef*np.exp(-1j*th))+e,VMAX*COS/abs(w)-np.cos(th),'vmax')
    v0=np.zeros(15,complex);v0[0]=SLACK;v0[ids]=w;i0=c.C@v0
    icoef=-(c.C[:,ids]@g)*np.conj(s)[None,:];ie=abs(icoef)*radius/(1-radius)
    for th in ANGLES:
        add(np.real(icoef*np.exp(-1j*th))+ie,limits*COS-np.real(i0*np.exp(-1j*th)),'current')
    return np.asarray(coef),np.asarray(rhs),np.array(kind)


def dispatch(demand,top=Topology(),radius=.15,limits=None):
    c=circuit(top);A,b,k=bounds(demand,top,radius,limits);hi=np.zeros(14);hi[c.ids-1]=1.
    d=np.asarray(demand,complex)
    if (d.real<0).any():raise ValueError('load-only dispatch')
    res=linprog(-d.real,A_ub=A,b_ub=b,bounds=list(zip(np.zeros(14),hi)),method='highs')
    if not res.success:raise RuntimeError(res.message)
    f=np.clip(res.x,0,hi);violation=max(A@f-b,default=0.)
    if violation>1e-7:raise RuntimeError('LP certificate residual')
    return f,violation


def check(demand,top=Topology(),limits=None):
    c=circuit(top);r=solve(demand,top);lim=c.limit if limits is None else limits
    violation=(not r['ok'] or np.any(r['vm'][c.ids]<VMIN-1e-7) or np.any(r['vm'][c.ids]>VMAX+1e-7) or np.any(r['current']>lim+1e-7))
    return r,bool(violation)
