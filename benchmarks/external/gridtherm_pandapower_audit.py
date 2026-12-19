#!/usr/bin/env python3
"""Independent P/Q AC replay for GridTherm v0.6.4; writes only new audit files.
Run from the root of the GridTherm checkout with its benchmark virtualenv.
The --local-only option verifies the case generator, not pandapower.
"""
import argparse
import hashlib
import importlib.metadata as md
import itertools
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from gridtherm.forecast_dispatch import pq_flow, pq_coeff
from gridtherm.forecast_audit import certificate
from gridtherm.network_ac_screen import ZT, ZTIE, TIE_I_MAX, VMIN, VMAX
from gridtherm.network_dispatch import RATED_MVA, K_MAX

TOL = 1e-6
POWER_TOL = 1e-5  # MW or MVAr


def cases(n=100, seed=6503):
    rng = np.random.default_rng(seed)
    for a,b,tie in itertools.product((False,True),repeat=3):
        av = np.array([a,b], dtype=bool)
        con = pq_coeff(a,b,tie)[0]
        if not con.any():
            yield av,tie,0,np.zeros(2),np.zeros(2),'deenergised'
            continue
        for j in range(n):
            p = rng.uniform(.01,16,2)*con
            q = rng.uniform(0,10,2)*con
            ratio = certificate(p,q,av,tie,True)['max_ratio']
            if not np.isfinite(ratio) or ratio <= 0:
                raise RuntimeError('Invalid certificate scaling')
            target = .999999 if j%2==0 else rng.uniform(.05,.95)
            yield av,tie,j,p*target/ratio,q*target/ratio,'boundary' if j%2==0 else 'interior'


def external(pp,p,q,av,tie,con):
    net=pp.create_empty_network(sn_mva=RATED_MVA)
    slack=pp.create_bus(net,vn_kv=33.)
    buses=[pp.create_bus(net,vn_kv=11.) for _ in range(2)]
    pp.create_ext_grid(net,slack,vm_pu=1.,va_degree=0.)
    trafos=[]
    for z,bus in enumerate(buses):
        trafos.append(pp.create_transformer_from_parameters(net,slack,bus,
            sn_mva=RATED_MVA,vn_hv_kv=33.,vn_lv_kv=11.,vk_percent=100*abs(ZT),
            vkr_percent=100*ZT.real,pfe_kw=0.,i0_percent=0.,shift_degree=0.,
            in_service=bool(av[z])))
        pp.create_load(net,bus,p_mw=float(p[z]),q_mvar=float(q[z]))
    zbase=11.**2/RATED_MVA
    line=pp.create_line_from_parameters(net,buses[0],buses[1],length_km=1.,
        r_ohm_per_km=ZTIE.real*zbase,x_ohm_per_km=ZTIE.imag*zbase,c_nf_per_km=0.,
        max_i_ka=TIE_I_MAX*RATED_MVA/(np.sqrt(3)*11.),in_service=bool(tie))
    pp.runpp(net,calculate_voltage_angles=True,trafo_model='t',trafo_loading='current',
             tolerance_mva=1e-9,check_connectivity=True,numba=False)
    if not net.converged: raise RuntimeError('pandapower did not converge')
    v=net.res_bus.loc[buses,'vm_pu'].to_numpy(float)
    k=np.r_[net.res_trafo.loc[trafos,'loading_percent'].to_numpy(float)/100.,
            float(net.res_line.loc[line,'i_ka'])*np.sqrt(3)*11./RATED_MVA]
    active=np.r_[av,bool(tie and con.all())]
    if not np.all(np.isfinite(k[active])):
        raise RuntimeError('Non-finite current on energised branch')
    if np.any(np.isinf(k[~active])) or np.any(np.abs(k[~active][np.isfinite(k[~active])])>TOL):
        raise RuntimeError('Nonzero current on deenergised branch')
    k[~active]=0.
    if not np.all(np.isfinite(v[con])) or not np.all(np.isnan(v[~con])):
        raise RuntimeError('Unexpected energised/disconnected bus voltages')
    sp=float(net.res_ext_grid.p_mw.sum()); sq=float(net.res_ext_grid.q_mvar.sum())
    return v,k,sp,sq


def maxerr(a,b):
    return float(np.max(np.abs(a-b),initial=0.))


def package_version(name):
    try: return md.version(name)
    except md.PackageNotFoundError: return "source checkout; distribution metadata unavailable"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases-per-topology',type=int,default=100)
    parser.add_argument('--seed',type=int,default=6503)
    parser.add_argument('--output',type=Path,default=Path('external_benchmarks/pandapower_v064'))
    parser.add_argument('--local-only',action='store_true')
    args=parser.parse_args()
    if args.cases_per_topology<1: parser.error('cases-per-topology must be positive')
    pp=None
    if not args.local_only:
        import pandapower as pp
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for av,tie,j,p,q,kind in cases(args.cases_per_topology,args.seed):
        row=dict(t1=bool(av[0]),t2=bool(av[1]),tie=bool(tie),case=j,kind=kind,
                 p_a=p[0],p_b=p[1],q_a=q[0],q_b=q[1],passed=False)
        try:
            con=pq_coeff(bool(av[0]),bool(av[1]),bool(tie))[0]
            c=certificate(p,q,av,tie,True);r=pq_flow(p,q,av,tie)
            row['certificate_ratio']=float(c['max_ratio']);row['local_residual']=float(r['res'])
            if not (r['ok'] and np.array_equal(r['con'],con) and c['max_ratio']<=1+TOL):
                raise RuntimeError('Local solver or certificate rejected generated case')
            if not (np.all(np.isfinite(r['v'][con])) and np.all(np.isnan(r['v'][~con]))):
                raise RuntimeError('Local connectivity mismatch')
            if (np.any(r['v'][con]<VMIN-TOL) or np.any(r['v'][con]>VMAX+TOL)
                or np.any(r['k'][:2]>K_MAX+TOL) or r['k'][2]>TIE_I_MAX+TOL):
                raise RuntimeError('Local electrical constraint violation')
            if pp is not None:
                v,k,sp,sq=external(pp,p,q,av,tie,con)
                row['voltage_error_pu']=maxerr(v[con],r['v'][con])
                row['transformer_current_error_pu']=maxerr(k[:2],r['k'][:2])
                row['tie_current_error_pu']=float(abs(k[2]-r['k'][2]))
                row['slack_p_error_mw']=float(abs(sp-p.sum()-r['loss']))
                qloss=RATED_MVA*np.dot(r['k']**2,[ZT.imag,ZT.imag,ZTIE.imag])
                row['slack_q_error_mvar']=float(abs(sq-q.sum()-qloss))
                if (max(row[k] for k in ('voltage_error_pu','transformer_current_error_pu','tie_current_error_pu'))>=TOL
                    or max(row['slack_p_error_mw'],row['slack_q_error_mvar'])>=POWER_TOL):
                    raise RuntimeError('Cross-solver discrepancy exceeds tolerance')
                if (np.any(v[con]<VMIN-TOL) or np.any(v[con]>VMAX+TOL)
                    or np.any(k[:2]>K_MAX+TOL) or k[2]>TIE_I_MAX+TOL):
                    raise RuntimeError('External electrical constraint violation')
            row['passed']=True
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'
        rows.append(row)
        if len(rows)%100==0:print(f'Completed {len(rows)} cases; {sum(not r["passed"] for r in rows)} failed',flush=True)
    d=pd.DataFrame(rows)
    csv=out/('local_cases.csv' if args.local_only else 'comparison.csv')
    d.to_csv(csv,index=False,float_format='%.16g')
    errors={k:float(d[k].max()) if d[k].notna().any() else None for k in d if '_error_' in k}
    try: head=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): head=None
    summary=dict(mode='local-only' if args.local_only else 'external',cases=len(d),passed=int(d.passed.sum()),
        failed=int((~d.passed).sum()),seed=args.seed,cases_per_energised_topology=args.cases_per_topology,
        tolerance_pu=TOL,tolerance_mw_mvar=POWER_TOL,maximum_errors=errors,git_head=head,
        python=sys.version,versions={k:package_version(k) for k in ['gridtherm','numpy','scipy','pandas']+(['pandapower'] if pp else [])},
        csv_sha256=hashlib.sha256(csv.read_bytes()).hexdigest())
    report=out/('local_summary.json' if args.local_only else 'summary.json')
    report.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2));print('CSV:',csv);print('Summary:',report)
    if summary['failed']:print(d.loc[~d.passed].to_string(index=False));return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
