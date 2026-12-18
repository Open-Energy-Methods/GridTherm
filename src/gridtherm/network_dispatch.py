"""Synthetic two-zone electrothermal dispatch. Not AC power flow or field rating.
Hourly LP dispatch with conservative secants of loading-guide rise curves, plus
independent nonlinear minute-resolution temperature replay. All inputs synthetic.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from .loading_guide import Params

RATED_MVA=10.; PF=.95; RATED_MW=RATED_MVA*PF; TIE_MW=5.
OIL_MAX=95.; HOT_MAX=110.; K_MAX=1.3; BPOWER=2.5; BENERGY=8.; ETA=.95
BASE=Params() # published example thermal curve; synthetic device, not original transformer
KNOTS=np.linspace(0,K_MAX,27)

@dataclass(frozen=True)
class Policy:
    name:str; dynamic:bool; flexible:bool; storage:bool; margin:float=0.; envelope:bool=False
POLICIES=[Policy('static',False,False,False),Policy('thermal',True,False,False),
          Policy('static_flex',False,True,True),Policy('thermal_flex',True,True,True),
          Policy('thermal_margin_flex',True,True,True,5.),Policy('thermal_storage',True,False,True),
          Policy('thermal_shift',True,True,False),Policy('thermal_envelope_flex',True,True,True,0.,True)]

@dataclass
class Scenario:
    id:int; weather:str; event:str; ambient:np.ndarray; demand:np.ndarray; available:np.ndarray; tie:np.ndarray; oil_scale:np.ndarray; winding_scale:np.ndarray


def scenarios(n=36,seed=610):
    rng=np.random.default_rng(seed);h=np.arange(72);hour=h%24
    for i in range(n):
        weather=['cold','mild','hot'][i%3];event=['none','T1','T2','T1_tie'][i//3%4]
        ambient={'cold':-3.,'mild':18.,'hot':34.}[weather]+4*np.cos(2*np.pi*(hour-15)/24)+rng.normal(0,.6,len(h))
        morning=np.exp(-((hour-8)/2.8)**2); evening=np.exp(-((hour-18)/3.7)**2)
        base=5.1+2.1*morning+4.3*evening+{'cold':1.4,'mild':0.,'hot':1.0}[weather]
        demand=np.maximum(0,np.column_stack([base,base*.86+.6])+rng.normal(0,.25,(72,2))+rng.normal(0,.35,(1,2)))
        av=np.ones((72,2),dtype=bool);tie=np.ones(72,dtype=bool)
        if event!='none':
            start=24+int(rng.integers(13,18));duration=int(rng.integers(7,15));av[start:start+duration,0 if event!='T2' else 1]=False
            if event=='T1_tie':tie[start+2:start+5]=False
        yield Scenario(i,weather,event,ambient,demand,av,tie,rng.uniform(.92,1.08,2),rng.uniform(.90,1.10,2))


def steady_rises(k,p=BASE):
    return p.oil_rise*((1+p.loss_ratio*np.asarray(k)**2)/(1+p.loss_ratio))**p.x,p.hot_factor*p.gradient*np.asarray(k)**p.y


def secants(values,knots=KNOTS):
    m=np.diff(values)/np.diff(knots);return m,values[:-1]-m*knots[:-1]


def initial(ambient):
    o,g=steady_rises(.55);return np.tile([ambient+o,g],(2,1))


class LP:
    def __init__(self):self.c=[];self.bounds=[];self.eq=[];self.ub=[]
    def var(self,shape,lo=0.,hi=None,cost=0.):
        shape=tuple(shape);n=int(np.prod(shape));ids=np.arange(len(self.c),len(self.c)+n).reshape(shape)
        lo=np.broadcast_to(lo,shape).ravel();hi=np.broadcast_to(hi,shape).ravel();cost=np.broadcast_to(cost,shape).ravel()
        self.bounds.extend(zip(lo,hi));self.c.extend(cost);return ids
    def row(self,terms,rhs,eq=False):
        (self.eq if eq else self.ub).append((terms,float(rhs)))
    def matrix(self,rows):
        r=[];c=[];v=[];b=[]
        for i,(terms,rhs) in enumerate(rows):
            b.append(rhs)
            for k,x in terms:r.append(i);c.append(k);v.append(x)
        return coo_matrix((v,(r,c)),shape=(len(rows),len(self.c))).tocsr(),np.asarray(b)
    def solve(self):
        A,b=self.matrix(self.eq);U,v=self.matrix(self.ub)
        res=linprog(self.c,A_ub=U,b_ub=v,A_eq=A,b_eq=b,bounds=self.bounds,method='highs')
        if not res.success:raise RuntimeError(res.message)
        return res.x


def dispatch_day(ambient,demand,av,tie,init,soc0,policy):
    """Perfect within-day inputs; daily task energy 5 MWh/zone, equal terminal SOC.
    LP temperature slack is explicitly penalised and reported.
    """
    N=len(ambient);assert N==24
    lp=LP();shape=(N,2);hour=np.arange(N)
    p=lp.var(shape,hi=RATED_MW*(K_MAX if policy.dynamic else 1.)*av,cost=1e-5)
    f=lp.var((N,),lo=-TIE_MW*tie,hi=TIE_MW*tie)
    shed=lp.var(shape,hi=demand,cost=1.)
    allowed=(hour>=8)&(hour<22) if policy.flexible else (hour>=17)&(hour<22)
    # Nonflexible: one MW each for five hours; flexible: 5 MWh within 14 hours.
    flex=lp.var(shape,hi=np.broadcast_to(allowed[:,None],shape)*(2. if policy.flexible else 1.))
    missed=lp.var((2,),hi=5.,cost=1.)
    ch=lp.var(shape,hi=BPOWER if policy.storage else 0.,cost=1e-3)
    dis=lp.var(shape,hi=BPOWER if policy.storage else 0.,cost=1e-3)
    soc=lp.var(shape,hi=BENERGY if policy.storage else 0.)
    ro=lp.var(shape,cost=1e-7);rg=lp.var(shape,cost=1e-7)
    oil=lp.var(shape,lo=-100.,hi=200.);grad=lp.var(shape,hi=150.)
    slack=lp.var(shape,cost=1e4)
    ao,ag=np.exp(-60*BASE.rates()[:2]);mo,bo=secants(steady_rises(KNOTS)[0]*(1.08 if policy.envelope else 1.));mg,bg=secants(steady_rises(KNOTS)[1]*(1.10 if policy.envelope else 1.))
    for z in range(2):
        lp.row([(flex[t,z],1.) for t in range(N)]+[(missed[z],1.)],5.,True)
        lp.row([(soc[-1,z],1.)],soc0[z],True)
        for t in range(N):
            lp.row([(p[t,z],1.),(f[t],-1. if z==0 else 1.),(shed[t,z],1.),(flex[t,z],-1.),(ch[t,z],-1.),(dis[t,z],1.)],demand[t,z],True)
            terms=[(soc[t,z],1.),(ch[t,z],-ETA),(dis[t,z],1/ETA)]
            if t:terms.append((soc[t-1,z],-1.))
            lp.row(terms,0. if t else soc0[z],True)
            for ind,m,b in [(ro,mo,bo),(rg,mg,bg)]:
                if av[t,z]:
                    for mm,bb in zip(m,b):lp.row([(p[t,z],mm/RATED_MW),(ind[t,z],-1.)],-bb)
                else:lp.row([(ind[t,z],1.)],0.,True)
            for x,r,a,offset,ini in [(oil,ro,ao,ambient[t],init[z,0]),(grad,rg,ag,0.,init[z,1])]:
                terms=[(x[t,z],1.),(r[t,z],-(1-a))]
                if t:terms.append((x[t-1,z],-a))
                lp.row(terms,(1-a)*offset+(0. if t else a*ini),True)
            # Sub-hour temperature bounds. Same nominal thermal constraints for static/dynamic.
            for frac in (.25,.5,.75,1.):
                a,b=ao**frac,ag**frac
                terms=[(ro[t,z],1-a),(slack[t,z],-1.)];rhs=OIL_MAX-policy.margin-(1-a)*ambient[t]
                if t:terms.append((oil[t-1,z],a))
                else:rhs-=a*init[z,0]
                lp.row(terms,rhs)
                terms=terms+[(rg[t,z],1-b)];rhs+=HOT_MAX-OIL_MAX
                if t:terms.append((grad[t-1,z],b))
                else:rhs-=b*init[z,1]
                lp.row(terms,rhs)
            if policy.envelope:
                # Each state is monotone within a constant-input hour. Bound their
                # sum at every instant using all endpoint combinations on each quarter.
                for left,right in zip((0.,.25,.5,.75),(.25,.5,.75,1.)):
                    for u,v in [(left,left),(left,right),(right,left),(right,right)]:
                        a,b=ao**u,ag**v
                        terms=[(ro[t,z],1-a),(rg[t,z],1-b),(slack[t,z],-1.)]
                        rhs=HOT_MAX-(1-a)*ambient[t]
                        if t:terms.extend([(oil[t-1,z],a),(grad[t-1,z],b)])
                        else:rhs-=a*init[z,0]+b*init[z,1]
                        lp.row(terms,rhs)
    x=lp.solve()
    return {name:x[ids] for name,ids in [('p',p),('tie',f),('shed',shed),('flex',flex),('missed',missed),('ch',ch),('dis',dis),('soc',soc),('oil',oil),('grad',grad),('slack',slack),('ro',ro),('rg',rg)]}


def replay(s,policy):
    state=initial(s.ambient[0]);soc0=np.full(2,4. if policy.storage else 0.);records=[];daily=[]
    for day in range(3):
        sl=slice(day*24,(day+1)*24);init=state.copy()
        d=dispatch_day(s.ambient[sl],s.demand[sl],s.available[sl],s.tie[sl],init,soc0,policy)
        bal=d['p']+d['shed']-s.demand[sl]-d['flex']-d['ch']+d['dis']+d['tie'][:,None]*np.array([-1.,1.]);prev=np.vstack([soc0,d['soc'][:-1]])
        socerr=d['soc']-prev-ETA*d['ch']+d['dis']/ETA
        daily.append(dict(scenario=s.id,policy=policy.name,day=day,flex_unserved_mwh=d['missed'].sum(),balance_error=np.abs(bal).max(),soc_error=np.abs(socerr).max(),terminal_soc_error=np.abs(d['soc'][-1]-soc0).max(),flex_error=np.abs(d['flex'].sum(0)+d['missed']-5).max(),simultaneous_charge_discharge=np.minimum(d['ch'],d['dis']).max(),planned_slack_Kh=d['slack'].sum()))
        for t in range(24):
            i=day*24+t
            for z in range(2):
                k=d['p'][t,z]/RATED_MW;o,g=steady_rises(k)
                if not s.available[i,z]:o=g=0.
                eq=np.array([s.ambient[i]+o*s.oil_scale[z],g*s.winding_scale[z]])
                times=np.arange(61);trajectory=eq+(state[z]-eq)*np.exp(-times[:,None]*BASE.rates()[:2]);state[z]=trajectory[-1];hot=trajectory.sum(1)
                records.append(dict(scenario=s.id,weather=s.weather,event=s.event,policy=policy.name,hour=i,zone=z,ambient=s.ambient[i],available=s.available[i,z],tie_available=s.tie[i],demand=s.demand[i,z],transformer_mw=d['p'][t,z],tie_mw=d['tie'][t],base_shed_mw=d['shed'][t,z],flex_served_mw=d['flex'][t,z],charge_mw=d['ch'][t,z],discharge_mw=d['dis'][t,z],soc_mwh=d['soc'][t,z],k=k,oil_end=state[z,0],hot_end=state[z].sum(),oil_peak=trajectory[:,0].max(),hot_peak=hot.max(),hot_excess_Kh=np.maximum(hot[1:]-HOT_MAX,0).sum()/60,oil_excess_Kh=np.maximum(trajectory[1:,0]-OIL_MAX,0).sum()/60,planned_hot_end=d['oil'][t,z]+d['grad'][t,z]))
        soc0=d['soc'][-1].copy()
    return pd.DataFrame(records),pd.DataFrame(daily)


def aggregate(hourly,daily):
    a=hourly.groupby(['scenario','weather','event','policy']).agg(base_ens_mwh=('base_shed_mw','sum'),peak_hot_C=('hot_peak','max'),peak_oil_C=('oil_peak','max'),hot_excess_Kh=('hot_excess_Kh','sum'),oil_excess_Kh=('oil_excess_Kh','sum'),peak_k=('k','max'),battery_throughput_mwh=('discharge_mw','sum')).reset_index()
    b=daily.groupby(['scenario','policy']).agg(flex_ens_mwh=('flex_unserved_mwh','sum'),planned_slack_Kh=('planned_slack_Kh','sum')).reset_index();a=a.merge(b);a['ens_mwh']=a.base_ens_mwh+a.flex_ens_mwh;a['any_thermal_exceedance']=(a.hot_excess_Kh+a.oil_excess_Kh)>1e-6
    return a


def main():
    import json
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path('results/v060');out.mkdir(parents=True,exist_ok=True)
    hours=[];days=[];manifest=[]
    for s in scenarios():
        manifest.append(dict(scenario=s.id,weather=s.weather,event=s.event,oil_scale_A=s.oil_scale[0],oil_scale_B=s.oil_scale[1],winding_scale_A=s.winding_scale[0],winding_scale_B=s.winding_scale[1],outage_A=int((~s.available[:,0]).sum()),outage_B=int((~s.available[:,1]).sum()),tie_outage=int((~s.tie).sum())))
        for p in POLICIES:
            h,d=replay(s,p);hours.append(h);days.append(d)
        print('scenario',s.id,flush=True)
    h=pd.concat(hours,ignore_index=True);d=pd.concat(days,ignore_index=True);a=aggregate(h,d)
    summary=a.groupby('policy').agg(mean_ens_mwh=('ens_mwh','mean'),total_ens_mwh=('ens_mwh','sum'),mean_base_ens_mwh=('base_ens_mwh','mean'),mean_flex_ens_mwh=('flex_ens_mwh','mean'),mean_hot_excess_Kh=('hot_excess_Kh','mean'),mean_oil_excess_Kh=('oil_excess_Kh','mean'),exceedance_cases=('any_thermal_exceedance','sum'),max_hot_C=('peak_hot_C','max'),max_k=('peak_k','max'),mean_battery_discharge_mwh=('battery_throughput_mwh','mean')).reset_index()
    comparisons=[];rng=np.random.default_rng(601)
    for left,right in [('static','thermal'),('static_flex','thermal_flex'),('thermal_flex','thermal_margin_flex'),('thermal','thermal_flex'),('thermal','thermal_storage'),('thermal','thermal_shift'),('thermal_flex','thermal_envelope_flex')]:
        x=a[a.policy==left].sort_values('scenario').ens_mwh.to_numpy();y=a[a.policy==right].sort_values('scenario').ens_mwh.to_numpy();delta=x-y
        means=delta[rng.integers(0,len(delta),(4000,len(delta)))].mean(1);comparisons.append(dict(reference=left,alternative=right,mean_ens_reduction_mwh=delta.mean(),bootstrap_p025=np.quantile(means,.025),bootstrap_p975=np.quantile(means,.975),wins=int((delta>1e-6).sum()),ties=int((abs(delta)<=1e-6).sum()),losses=int((delta< -1e-6).sum())))
    for name,obj in [('scenario_manifest',pd.DataFrame(manifest)),('hourly',h),('daily_audit',d),('scenario_metrics',a),('summary',summary),('paired_comparison',pd.DataFrame(comparisons)),('weather_event_summary',a.groupby(['weather','event','policy']).agg(mean_ens_mwh=('ens_mwh','mean'),exceedance_cases=('any_thermal_exceedance','sum')).reset_index())]:obj.to_csv(out/f'{name}.csv',index=False,float_format='%.10g')
    fig,ax=plt.subplots(figsize=(9,5));ax.scatter(summary.mean_ens_mwh,summary.exceedance_cases,s=65)
    for r in summary.itertuples():ax.annotate(r.policy,(r.mean_ens_mwh,r.exceedance_cases),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean unserved energy per 72-hour scenario (MWh)',ylabel='Scenarios with thermal exceedance (of 36)',title='Synthetic reliability–thermal trade-off');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'tradeoff.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for p in ['static','thermal','thermal_flex','thermal_envelope_flex']:
        q=h[(h.scenario==3)&(h.policy==p)];g=q.groupby('hour');axs[0].plot(g.base_shed_mw.sum(),label=p);axs[1].plot(g.k.max(),label=p);axs[2].plot(g.hot_peak.max(),label=p)
    axs[0].set_ylabel('Base shed (MW)');axs[1].set_ylabel('Max loading (p.u.)');axs[2].set_ylabel('Max hot spot (°C)');axs[2].set_xlabel('Elapsed hour');axs[2].axhline(HOT_MAX,ls='--',c='k',lw=.8);axs[0].legend(ncol=2,fontsize=8)
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle('Predetermined scenario 3: cold weather, T1 outage');fig.tight_layout();fig.savefig(out/'case3.png',dpi=180);plt.close(fig)
    audit={k:float(d[k].max()) for k in ['balance_error','soc_error','terminal_soc_error','flex_error','simultaneous_charge_discharge','planned_slack_Kh']};audit.update(max_tie_violation=float(np.maximum(abs(h.tie_mw)-TIE_MW*h.tie_available,0).max()),max_outage_flow=float(h.loc[~h.available,'transformer_mw'].abs().max()),max_loading_violation=float(np.maximum(h.k-np.where(h.policy.str.startswith('static'),1.,K_MAX),0).max()),scenarios=len(a.scenario.unique()),policies=len(POLICIES),lp_solves=len(d),hour_zone_rows=len(h));(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(summary.to_string(index=False));print(audit)

if __name__=='__main__':main()
