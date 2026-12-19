"""Operating-point-centred AC restrictions and feasible local nonlinear OPF.
Load-only, balanced, research benchmark. No global optimum is asserted.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog, minimize
from .cigre_mv import BASE_MVA, VMIN, VMAX, circuit, solve, dispatch, check
from .cigre_study import RADIUS

M=32
TH=2*np.pi*np.arange(M)/M
COS=np.cos(np.pi/M)

def realmap(K):
    """Real representation of z -> z - K conjugate(z)."""
    n=len(K);I=np.eye(n)
    return np.block([[I-K.real,-K.imag],[-K.imag,I+K.real]])

def unpack(x):
    n=x.shape[0]//2
    return x[:n]+1j*x[n:]

@dataclass
class Center:
    ids:np.ndarray
    f:np.ndarray
    v:np.ndarray
    i:np.ndarray
    linear:np.ndarray
    gain:np.ndarray
    ilinear:np.ndarray
    igain:np.ndarray
    s0:np.ndarray
    d:np.ndarray
    offset:np.ndarray
    ioffset:np.ndarray


def center(demand,top,f):
    c=circuit(top);ids=c.ids;d=np.asarray(demand)[ids-1]/BASE_MVA
    r=solve(demand*f,top);assert r['ok']
    v=r['v'][ids];s0=d*f[ids-1];B=c.Z/np.conj(v)[None,:]/v[:,None]
    L=realmap(B*np.conj(s0)[None,:]);A=unpack(np.linalg.solve(L,np.r_[B.real,B.imag]));D=unpack(np.linalg.solve(L,np.r_[-B.imag,B.real]))
    U=(A-1j*D)/2;V=(A+1j*D)/2
    lin=-(U*np.conj(d)[None,:]+V*d[None,:]);gain=abs(U)+abs(V)
    H=c.C[:,ids]*v[None,:];il=H@lin;ig=abs(H@U)+abs(H@V)
    e0=(c.w-c.Z@np.conj(s0/v)-v)/v
    off=unpack(np.linalg.solve(L,np.r_[e0.real,e0.imag]))
    return Center(ids,f.copy(),v,c.C@r['v'],lin,gain,il,ig,s0,d,off,H@off)


def centered_bounds(z,r,limits):
    """A[x,t] <= b, x=delta fraction, t>=abs(x). Sufficient contraction
    and enclosure via the preconditioned quadratic remainder. Current and
    voltage projection polygons are aligned with each center.
    """
    if not 0<r<.5:raise ValueError('radius')
    n=len(z.ids); A=[]; b=[]
    def add(a,t,b0):
        A.append(np.c_[a,t]);b.append(np.broadcast_to(b0,(len(a),)))
    I=np.eye(n);zero=np.zeros((n,n));add(I,-I,0.);add(-I,-I,0.)
    E=z.gain*(abs(z.d)*r/(1-r))[None,:];e0=z.gain@(abs(z.s0)*r*r/(1-r))+abs(z.offset)
    EI=z.igain*(abs(z.d)*r/(1-r))[None,:];ei0=z.igain@(abs(z.s0)*r*r/(1-r))+abs(z.ioffset)
    # Derivative bound for the preconditioned nonlinear map; strict contraction.
    add(zero,z.gain*abs(z.d)[None,:]/(1-r)**2,.999-z.gain@(abs(z.s0)*(2*r+r*r)/(1-r)**2))
    add(-z.linear.real,E,1-VMIN/abs(z.v)-e0)
    for th in TH:
        add(np.real(z.linear*np.exp(-1j*th)),E,r*COS-e0)
    for th in TH+np.pi/M:
        add(np.real(z.linear*np.exp(-1j*th)),E,VMAX*COS/abs(z.v)-np.cos(th)-e0)
        ph=np.exp(-1j*(th+np.angle(z.i)))
        add(np.real(z.ilinear*ph[:,None]),EI,limits*COS-np.real(z.i*ph)-ei0)
    return np.vstack(A),np.concatenate(b)


def centered_step(demand,top,f,radius,limits=None,z=None):
    c=circuit(top);limits=c.limit if limits is None else np.asarray(limits)
    if not len(c.ids):return f.copy(),0.,False
    z=center(demand,top,f) if z is None else z;n=len(z.ids);A,b=centered_bounds(z,radius,limits)
    base=f[z.ids-1];weights=np.asarray(demand).real[z.ids-1]
    res=linprog(np.r_[-weights,np.zeros(n)],A_ub=A,b_ub=b,bounds=list(zip(-base,1-base))+[(0,1)]*n,method='highs')
    if not res.success:return f.copy(),np.nan,False
    residual=float(max(A@res.x-b,default=0.))
    if residual>1e-8:return f.copy(),residual,False
    out=f.copy();out[z.ids-1]=np.clip(base+res.x[:n],0,1)
    _,bad=check(demand*out,top,limits)
    if bad:raise RuntimeError('certificate replay failed')
    return out,residual,True


def adaptive(demand,top,limits=None,rounds=3,radii=(.008,.025,.065)):
    c=circuit(top);limits=c.limit if limits is None else np.asarray(limits);d=np.asarray(demand);w=d.real
    f,_=dispatch(d,top,RADIUS,limits);base=f.copy();count=0;maxres=0.;no_load=0
    if not len(c.ids):return f,dict(steps=0,solves=0,max_residual=0.,fallback=False,no_load=0)
    upper=w[c.ids-1].sum()
    if upper-w@f>1e-7:
        for r in (.09,.12,.20,.25):
            try:g,_=dispatch(d,top,r,limits);count+=1
            except RuntimeError:continue
            if w@g>w@f+1e-8:f=g;no_load+=1
    steps=0
    for _ in range(rounds):
        if upper-w@f<1e-7:break
        z=center(d,top,f);best=f
        for rad in radii:
            g,e,ok=centered_step(d,top,f,rad,limits,z);count+=1
            if ok:
                maxres=max(maxres,e)
                if w@g>w@best+1e-8:best=g
        if w@best<=w@f+1e-7:break
        f=best;steps+=1
    return f,dict(steps=steps,solves=count,max_residual=maxres,fallback=bool(w@f<=w@base+1e-7),no_load=no_load)


def nonlinear(demand,top,limits=None,start=None):
    """Reduced-space SLSQP; analytic implicit sensitivities. Accept only
    independently replayed feasible improvements. No global guarantee."""
    c=circuit(top);limits=c.limit if limits is None else np.asarray(limits);d=np.asarray(demand);ids=c.ids;w=d.real
    f,_=dispatch(d,top,RADIUS,limits) if start is None else (start.copy(),0.)
    if not len(ids):return f,dict(success=True,accepted=True,nit=0,message='blackout')
    active=ids-1;use=np.flatnonzero(abs(d[active])>1e-12);k=len(use);base=f.copy();full=np.zeros(14);full[active]=1
    r,bad=check(d*full,top,limits)
    if not bad:return full,dict(success=True,accepted=True,nit=0,message='full demand feasible; global load-only upper bound attained')
    if not k:return f,dict(success=True,accepted=True,nit=0,message='no demand')
    Y=c.Y[np.ix_(ids,ids)];C=c.C[:,ids];s=d[active]/BASE_MVA;n=len(ids);cache={}
    def evaluate(x):
        if 'x' in cache and np.array_equal(x,cache['x']):return cache['g'],cache['j']
        ff=base.copy();ff[active[use]]=x;r=solve(d*ff,top);v=r['v'][ids];I=(c.Y@r['v'])[ids];cur=c.C@r['v'];
        if not r['ok'] or not np.isfinite(v).all():return np.full(2*n+len(cur),-1e3),np.zeros((2*n+len(cur),k))
        # ds = diag(conj(I)) dv + diag(v) conj(Y dv)
        A=np.diag(np.conj(I));B=v[:,None]*np.conj(Y);P=A+B;Q=1j*(A-B);J=np.block([[P.real,Q.real],[P.imag,Q.imag]])
        T=np.zeros((n,k),complex);T[use,np.arange(k)]=-s[use];dv=unpack(np.linalg.solve(J,np.r_[T.real,T.imag]));dc=C@dv
        gv=2*np.real(np.conj(v)[:,None]*dv);gi=2*np.real(np.conj(cur)[:,None]*dc)
        g=np.r_[abs(v)**2-VMIN**2,VMAX**2-abs(v)**2,limits**2-abs(cur)**2];j=np.vstack([gv,-gv,-gi]);cache.update(x=x.copy(),g=g,j=j);return g,j
    res=minimize(lambda x:-w[active[use]]@x,base[active[use]],jac=lambda x:-w[active[use]],bounds=[(0,1)]*k,constraints=[dict(type='ineq',fun=lambda x:evaluate(x)[0],jac=lambda x:evaluate(x)[1])],method='SLSQP',options={'ftol':1e-10,'maxiter':80})
    g=base.copy();g[active[use]]=np.clip(res.x,0,1);_,bad=check(d*g,top,limits)
    accept=not bad and w@g>=w@base-1e-8
    return (g if accept else base),dict(success=bool(res.success),accepted=bool(accept),nit=int(res.nit),message=str(res.message))
