"""Run on Windows benchmark environment with pandapower==3.3.0.
No writes to frozen results. Compare the reconstructed circuit against native CIGRE.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .cigre_mv import BASE_MVA,LINES,DEMAND,circuit,solve,dispatch,Topology
from .cigre_study import TOPOLOGIES,case_generator,RADIUS

TOL=1e-6; PTOL=1e-5

def native(pp,top,s):
    from pandapower.networks import create_cigre_network_mv
    net=create_cigre_network_mv(with_der=False)
    assert len(net.bus)==15 and len(net.line)==15 and len(net.trafo)==2
    assert abs(net.f_hz-50)<1e-10
    # Verify source topology and numeric data before applying the experiment.
    raw=np.zeros(14,complex)
    for row in net.load.itertuples():raw[int(row.bus)-1]+=complex(row.p_mw,row.q_mvar)*row.scaling
    assert np.max(abs(raw-DEMAND))<1e-9
    for i,(a,b,km,cable,op) in enumerate(LINES):
        x=net.line.loc[i];assert (int(x.from_bus),int(x.to_bus))==(a,b) and abs(x.length_km-km)<1e-10
        vals=(.501,.716,151.1749,.145) if cable else (.510,.366,10.09679,.195)
        assert np.allclose([x.r_ohm_per_km,x.x_ohm_per_km,x.c_nf_per_km,x.max_i_ka],vals,rtol=0,atol=1e-9)
    for i,b in enumerate((1,12)):
        x=net.trafo.loc[i];assert (int(x.hv_bus),int(x.lv_bus))==(0,b)
        assert np.allclose([x.sn_mva,x.vkr_percent,x.vk_percent,x.shift_degree,x.pfe_kw,x.i0_percent],[25,.16,12.00107,30,0,0],atol=1e-9,rtol=0)
        net.trafo.at[i,'in_service']=top.transformers[i]
    for i in range(3):
        mask=(net.switch.et=='l')&(net.switch.element==i+12)
        assert mask.sum()==2 and net.switch.loc[mask,'closed'].sum()==1
        if top.ties[i]:net.switch.loc[mask,'closed']=True
    for i in top.failed_lines:net.line.at[i,'in_service']=False
    net.load['in_service']=False
    for b,x in enumerate(s,1):pp.create_load(net,b,p_mw=float(x.real),q_mvar=float(x.imag))
    pp.runpp(net,calculate_voltage_angles=True,trafo_model='t',trafo_loading='current',tolerance_mva=1e-9,check_connectivity=True,numba=False,init='flat')
    if not net.converged:raise RuntimeError('pandapower did not converge')
    v=net.res_bus.vm_pu.to_numpy()*np.exp(1j*np.deg2rad(net.res_bus.va_degree.to_numpy()))
    currents=[]
    for x in net.res_trafo.itertuples():currents.extend([x.i_hv_ka*np.sqrt(3)*110/BASE_MVA,x.i_lv_ka*np.sqrt(3)*20/BASE_MVA])
    for x in net.res_line.itertuples():currents.extend([x.i_from_ka*np.sqrt(3)*20/BASE_MVA,x.i_to_ka*np.sqrt(3)*20/BASE_MVA])
    slack=complex(net.res_ext_grid.p_mw.sum(),net.res_ext_grid.q_mvar.sum())
    return v,np.asarray(currents),slack

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cases',type=int,default=24);parser.add_argument('--out',default='external_benchmarks/cigre_v065');args=parser.parse_args()
    import pandapower as pp
    if pp.__version__!='3.3.0':raise RuntimeError('Require pandapower 3.3.0 for source match')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    cases=list(case_generator(args.cases));cases.append(('stock',Topology(),-1,'raw_stock',DEMAND.copy()))
    cases.append(('meshed',TOPOLOGIES['meshed'],-1,'raw_meshed',DEMAND.copy()))
    for name,top in TOPOLOGIES.items():
        f,_=dispatch(DEMAND,top,RADIUS);cases.append((name,top,-2,'cert_dispatch',DEMAND*f))
    for name,top,j,kind,s in cases:
        row=dict(topology=name,case=j,kind=kind,status='FAIL',error='')
        try:
            local=solve(s,top);c=circuit(top);ids=np.r_[0,c.ids];off=np.setdiff1d(np.arange(15),ids)
            if not local['ok']:raise RuntimeError('local failed')
            v,k,slack=native(pp,top,s)
            if not np.all(np.isfinite(v[ids])) or not np.all(np.isnan(v[off])):raise RuntimeError('connectivity mismatch')
            active=np.any(abs(c.C)>0,axis=1)
            if not np.all(np.isfinite(k[active])):raise RuntimeError('active terminal current missing')
            if np.any(np.isinf(k[~active])) or np.any(abs(k[~active][np.isfinite(k[~active])])>TOL):raise RuntimeError('inactive terminal current nonzero')
            k[~active]=0.
            row.update(voltage_error_pu=float(max(abs(v[ids]-local['v'][ids]))),magnitude_error_pu=float(max(abs(abs(v[ids])-local['vm'][ids]))),current_error_pu=float(max(abs(k-local['current']))),slack_p_error_mw=float(abs(slack.real-local['slack'].real)),slack_q_error_mvar=float(abs(slack.imag-local['slack'].imag)))
            if max(row['voltage_error_pu'],row['current_error_pu'])<TOL and max(row['slack_p_error_mw'],row['slack_q_error_mvar'])<PTOL:row['status']='PASS'
            else:row['error']='comparison exceeds tolerance'
        except Exception as exc:row['error']=repr(exc)
        rows.append(row)
        if len(rows)%25==0:print(f'Completed {len(rows)}, failures {sum(x["status"]!="PASS" for x in rows)}',flush=True)
    d=pd.DataFrame(rows);path=out/'comparison.csv';d.to_csv(path,index=False);summary=dict(cases=len(d),passed=int((d.status=='PASS').sum()),failed=int((d.status!='PASS').sum()),pandapower=pp.__version__,python=sys.version,seed=6505,tolerance_pu=TOL,tolerance_mw_mvar=PTOL,maximum_errors={k:float(d[k].max()) if k in d and d[k].notna().any() else None for k in ['voltage_error_pu','magnitude_error_pu','current_error_pu','slack_p_error_mw','slack_q_error_mvar']},csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest());(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));sys.exit(int(summary['failed']>0))
if __name__=='__main__':main()
