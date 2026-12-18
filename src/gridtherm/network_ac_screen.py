"""Independent nonlinear balanced AC screening of transport dispatch (research-only).
Three buses, ideal 1 pu slack, two transformers and switchable tie. Fixed synthetic
series impedances on 10 MVA base; no shunts, taps, protection or island controls.
AC flow is not dispatch: no attempt is made to force the LP's arbitrary tie flow.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import root
from .network_dispatch import RATED_MVA,PF,TIE_MW,K_MAX,BASE,steady_rises,initial,scenarios,HOT_MAX,OIL_MAX

ZT=.01+.06j; ZTIE=.015+.04j
VMIN=.95;VMAX=1.05;TIE_I_MAX=TIE_MW/(PF*RATED_MVA)

def power_flow(load_mw,available,tie_closed):
    p=np.asarray(load_mw,dtype=float);av=np.asarray(available,dtype=bool)
    if p.shape!=(2,) or av.shape!=(2,):raise ValueError('two zones required')
    connected=av.copy()
    if tie_closed and av.any():connected[:]=True
    edges=[]
    for i in range(2):
        if av[i]:edges.append((0,i+1,ZT,i))
    if tie_closed and connected.all():edges.append((1,2,ZTIE,2))
    y=np.zeros((3,3),complex)
    for i,j,z,k in edges:
        a=1/z;y[i,i]+=a;y[j,j]+=a;y[i,j]-=a;y[j,i]-=a
    ids=np.flatnonzero(connected)+1
    target=-p[connected]/RATED_MVA*(1+1j*np.tan(np.arccos(PF)))
    def voltage(x):
        v=np.zeros(3,complex);v[0]=1;v[ids]=x[:len(ids)]+1j*x[len(ids):];return v
    def fun(x):
        v=voltage(x);delta=(v*np.conj(y@v))[ids]-target;return np.r_[delta.real,delta.imag]
    if len(ids):
        sol=root(fun,np.r_[np.ones(len(ids)),np.zeros(len(ids))],tol=1e-10)
        v=voltage(sol.x);err=np.max(np.abs(fun(sol.x)));ok=bool(err<1e-8 and np.all(abs(v[ids])>.5))
    else:v=voltage(np.array([]));err=0.;ok=True
    # Non-slack-connected zones not solved. Their local real-power balance is checked separately.
    island_error=float(np.max(abs(p[~connected]),initial=0));ok=ok and island_error<1e-7
    currents=np.zeros(3);powers=np.zeros(3);loss=0.
    for i,j,z,k in edges:
        I=(v[i]-v[j])/z;currents[k]=abs(I);powers[k]=(v[i]*np.conj(I)).real*RATED_MVA;loss+=abs(I)**2*z.real*RATED_MVA
    slack=(v[0]*np.conj((y@v)[0])).real*RATED_MVA
    return dict(ok=ok,connected=connected,voltages=np.where(connected,abs(v[1:]),np.nan),currents=currents,branch_p=powers,loss_mw=loss,slack_mw=slack,residual_pu=err,island_net_error_mw=island_error,power_balance_error_mw=abs(slack-p[connected].sum()-loss))


def external_pandapower(load_mw,available,tie_closed):
    """Optional independent library comparison. Missing upstream dependency raises ImportError."""
    import pandapower as pp
    net=pp.create_empty_network(sn_mva=RATED_MVA)
    a=pp.create_bus(net,vn_kv=33.);b=[pp.create_bus(net,vn_kv=11.) for _ in range(2)];pp.create_ext_grid(net,a,vm_pu=1.)
    for i in range(2):
        pp.create_transformer_from_parameters(net,a,b[i],sn_mva=RATED_MVA,vn_hv_kv=33.,vn_lv_kv=11.,vk_percent=100*abs(ZT),vkr_percent=100*ZT.real,pfe_kw=0.,i0_percent=0.,shift_degree=0.,in_service=bool(available[i]))
        pp.create_load(net,b[i],p_mw=float(load_mw[i]),q_mvar=float(load_mw[i]*np.tan(np.arccos(PF))))
    zbase=11.**2/RATED_MVA
    pp.create_line_from_parameters(net,b[0],b[1],length_km=1.,r_ohm_per_km=ZTIE.real*zbase,x_ohm_per_km=ZTIE.imag*zbase,c_nf_per_km=0.,max_i_ka=TIE_I_MAX*RATED_MVA/(np.sqrt(3)*11.),in_service=bool(tie_closed))
    pp.runpp(net,calculate_voltage_angles=True,trafo_model='t',trafo_loading='current',tolerance_mva=1e-9)
    return net.res_bus.vm_pu.loc[b].to_numpy(),net.res_trafo.loading_percent.to_numpy()/100.


def main():
    import json,sys
    out=Path('results/v060');h=pd.read_csv(out/'hourly.csv');rows=[];meta={s.id:s for s in scenarios()}
    for (sid,pol),group in h.groupby(['scenario','policy'],sort=True):
        s=meta[sid];state=initial(s.ambient[0]);static=pol.startswith('static')
        for t,g in group.groupby('hour',sort=True):
            g=g.sort_values('zone');served=g.demand.to_numpy()-g.base_shed_mw.to_numpy()+g.flex_served_mw.to_numpy();net=served+g.charge_mw.to_numpy()-g.discharge_mw.to_numpy()
            r=power_flow(net,g.available.to_numpy(),bool(g.tie_available.iloc[0]));k=r['currents'][:2];peak=[];oilpeak=[]
            for z in range(2):
                o,w=steady_rises(k[z]);o,w=(o,w) if g.available.iloc[z] else (0.,0.);eq=np.array([s.ambient[t]+o*s.oil_scale[z],w*s.winding_scale[z]]);traj=eq+(state[z]-eq)*np.exp(-np.arange(61)[:,None]*BASE.rates()[:2]);state[z]=traj[-1];peak.append(traj.sum(1).max());oilpeak.append(traj[:,0].max())
            vv=r['voltages'];vbad=bool(np.any((vv<VMIN-1e-8)|(vv>VMAX+1e-8)));over=bool(np.any(k>(1. if static else K_MAX)+1e-8));tieover=bool(r['currents'][2]>TIE_I_MAX+1e-8)
            rows.append(dict(scenario=sid,policy=pol,hour=t,converged=r['ok'],voltage_A=vv[0],voltage_B=vv[1],k_A=k[0],k_B=k[1],tie_current_pu=r['currents'][2],loss_mw=r['loss_mw'],slack_mw=r['slack_mw'],max_k_difference=np.max(abs(k-g.k.to_numpy())),tie_p_difference_mw=abs(r['branch_p'][2]-g.tie_mw.iloc[0]),voltage_violation=vbad,transformer_violation=over,tie_violation=tieover,thermal_violation=max(peak)>HOT_MAX+1e-8 or max(oilpeak)>OIL_MAX+1e-8,max_hot_C=max(peak),island_served_mw=served[~r['connected']].sum(),residual_pu=r['residual_pu'],power_balance_error_mw=r['power_balance_error_mw'],island_net_error_mw=r['island_net_error_mw']))
    a=pd.DataFrame(rows);a['any_electrical_violation']=a.voltage_violation|a.transformer_violation|a.tie_violation|(~a.converged);a['any_unverified_island_service']=a.island_served_mw>1e-8
    summary=a.groupby('policy').agg(hours=('hour','size'),converged_hours=('converged','sum'),voltage_violation_hours=('voltage_violation','sum'),transformer_violation_hours=('transformer_violation','sum'),tie_violation_hours=('tie_violation','sum'),any_electrical_violation_hours=('any_electrical_violation','sum'),thermal_violation_hours=('thermal_violation','sum'),island_service_hours=('any_unverified_island_service','sum'),mean_losses_mw=('loss_mw','mean'),mean_abs_tie_difference_mw=('tie_p_difference_mw','mean'),max_hot_C=('max_hot_C','max')).reset_index()
    a.to_csv(out/'ac_screen_hourly.csv',index=False,float_format='%.10g');summary.to_csv(out/'ac_screen_summary.csv',index=False,float_format='%.10g');audit={k:float(a[k].max()) for k in ['residual_pu','power_balance_error_mw','island_net_error_mw']};audit.update(rows=len(a),upstream_pandapower_executed=False);(out/'ac_screen_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(summary.to_string(index=False));print(audit)
    if '--external' in sys.argv:
        comparisons=[]
        for load,av,tie in [([5.,6.],[True,True],True),([4.,3.],[True,True],False),([2.,4.],[False,True],True),([4.,2.],[True,False],True)]:
            local=power_flow(load,av,tie);v,k=external_pandapower(np.array(load),av,tie);comparisons.append(dict(load=str(load),max_voltage_error=float(np.nanmax(abs(v-local['voltages']))),max_current_error=float(np.nanmax(abs(k-local['currents'][:2])))))
        d=pd.DataFrame(comparisons);d.to_csv(out/'pandapower_comparison.csv',index=False);assert d.max_voltage_error.max()<1e-6 and d.max_current_error.max()<1e-6

if __name__=='__main__':main()
