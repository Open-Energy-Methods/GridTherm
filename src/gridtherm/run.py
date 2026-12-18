"""Run immutable-data audit and chronological 2023 pilot; no annual load conversion."""
import argparse,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from .data import load,verify,event_labels,energised,metrics
from .thermal import simulate,matrices

TARGETS=['top_oil_c','lv_hot_c']

def fit(u,y,dt,coupled):
    initial=np.log([.08,.12,.5,1.2,2.,25.] if coupled else [.08,.5,1.2,2.,1.,25.])
    mask=np.isfinite(y)
    def residual(logp): return (simulate(np.exp(logp),u,y[0],dt,coupled)-y)[mask]
    r=least_squares(residual,initial,bounds=(np.log([1e-4]*6),np.log([200.]*6)),max_nfev=300,ftol=1e-10)
    return np.exp(r.x), {'success':bool(r.success),'message':r.message,'nfev':r.nfev,'jacobian_condition':float(np.linalg.cond(r.jac))}

def main(root,out):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True)
    a,c,t=load(root); events=event_labels(t);events.to_csv(out/'event_labels.csv',index=False)
    expected=pd.date_range('2024-01-01','2024-12-31 23:00',freq='h');missing=expected.difference(a.index)
    ref={name:metrics(c[name],a[name]) for name in ('top_oil_c','bottom_oil_c')}
    force=a.clamp_kn-a.clamp_kn.dropna().iloc[0]
    ref['clamp_change_kn_initial_reference']=metrics(c.clamp_change_kn,force)
    ref['clamp_correlation']=float(c.clamp_change_kn.corr(force))
    audit={'integrity':verify(root),'annual_rows':len(a),'annual_missing_timestamps':len(missing),'annual_missing_values':a.isna().sum().to_dict(),'annual_complete_rows':int(a.notna().all(axis=1).sum()),'transient_rows':len(t),'transient_missing_values':t.isna().sum().to_dict(),'transient_nonminute_intervals':int((t.index.to_series().diff().dropna()!=pd.Timedelta(minutes=1)).sum()),'published_model_agreement':ref,'annual_statistics':a.describe().to_dict(),'transient_statistics':t.describe().to_dict(),'annual_clock':'unspecified timezone; no DST conversion','annual_electrical_convention':'unresolved; no conversion to MVA'}
    (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    # fixed chronological split at elapsed 8 days: O7/O8 entirely unseen during fitting.
    q=t.iloc[::5].copy();h=q.index.total_seconds().to_numpy()/3600;dt=5/60
    cut=int(np.searchsorted(h,192.));y=q[TARGETS].to_numpy()
    def inputs(shift=0.,o8_on=False):return np.c_[q.ambient_c,energised(h,events,shift,o8_on),(q.power_mva/40.)**2]
    u=inputs(); rows=[]; meta={}; predictions=pd.DataFrame({'elapsed_h':h,'split':np.where(h<192,'train','heldout'),'ambient_c':q.ambient_c.to_numpy(),'power_mva':q.power_mva.to_numpy(),'energised_assumed':u[:,1],'measured_top_oil_c':y[:,0],'measured_lv_hot_c':y[:,1]})
    # Entire holdout open-loop after one observed initial condition, with measured future inputs.
    for name,coupled in [('independent_rc',False),('coupled_rc',True)]:
        p,info=fit(u[:cut],y[:cut],dt,coupled)
        if not info['success']:raise RuntimeError(info)
        meta[name]={'parameters':p.tolist(),'parameter_names':['a','b','c','g0','g1','g2'] if coupled else ['a','c','g0','g1','g3','g2'],'fit':info,'eigenvalues_per_h':np.linalg.eigvals(matrices(p,coupled)[0]).tolist()}
        pred_train=simulate(p,u[:cut],y[0],dt,coupled)
        for variant,shift,o8 in [('nominal',0,False),('o8_remains_energised',0,True),('early_labels',-2,False),('late_labels',2,False)]:
            uv=inputs(shift,o8)
            pv=p if shift==0 else fit(uv[:cut],y[:cut],dt,coupled)[0]
            pred=simulate(pv,uv[cut:],y[cut],dt,coupled)
            for i,target in enumerate(TARGETS):
                rows.append(dict(model=name,variant=variant,split='heldout',target=target,**metrics(pred[1:,i],y[cut+1:,i])))
            if variant=='nominal':
                full=np.r_[pred_train,pred]
                for i,target in enumerate(TARGETS):
                    predictions[f'{name}_{target}']=full[:,i]
                    rows.append(dict(model=name,variant=variant,split='train',target=target,**metrics(pred_train[1:,i],y[1:cut,i])))
    for i,target in enumerate(TARGETS):
        rows.append(dict(model='constant_initial',variant='nominal',split='heldout',target=target,**metrics(np.full(len(y)-cut-1,y[cut,i]),y[cut+1:,i])))
    pd.DataFrame(rows).to_csv(out/'pilot_metrics.csv',index=False);predictions.to_csv(out/'pilot_predictions.csv',index=False)
    meta['protocol']={'sample_interval_minutes':5,'cut_elapsed_h':192,'input':'observed ambient and power; assumed energisation; zero-order hold','train':'0 <= elapsed < 192 h','test':'192 < elapsed <=264 h; measured initial states at 192 h','sensitivity':'refit with O1/O4 shifted ±2 h; O8 status alternative evaluated without refit','environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}}
    (out/'pilot_model.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for i,target in enumerate(TARGETS):
        ax[i].plot(h/24,y[:,i],label='Measured',color='black',lw=1)
        for name in ('independent_rc','coupled_rc'):ax[i].plot(h/24,predictions[f'{name}_{target}'],label=name.replace('_',' '),lw=1,alpha=.85)
        ax[i].axvline(8,color='gray',ls='--');ax[i].set_ylabel(target.replace('_',' ')+' (°C)');ax[i].grid(alpha=.2);ax[i].legend(loc='upper left',ncol=3,fontsize=8)
    ax[-1].set_xlabel('Elapsed days');fig.suptitle('2023 transient pilot | fit before day 8; held-out replay after day 8');fig.tight_layout();fig.savefig(out/'pilot.png',dpi=150);plt.close(fig)
    print(pd.DataFrame(rows).query("variant=='nominal'").to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',default='data/raw');parser.add_argument('--out',default='results');args=parser.parse_args();main(args.data,args.out)
