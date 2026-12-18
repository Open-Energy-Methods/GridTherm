"""Same M5 topology, controlled observation subsets during fitting and test initialisation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import load,event_labels,energised,metrics
from .qualification import fit,replay,TARGETS,names,sim

def main(root='data/raw',out='results/v020'):
    out=Path(out);a,c,t=load(root);q=t.iloc[::5];h=q.index.total_seconds().to_numpy()/3600;cut=np.searchsorted(h,192);dt=1/12
    y=np.column_stack([q[k].to_numpy() if k else np.full(len(q),np.nan) for k in TARGETS]);u=np.c_[q.ambient_c,energised(h,event_labels(t)),(q.power_mva/40)**2];rows=[];details={}
    for label,idx in [('top_lv',[0,1]),('plus_bottom',[0,1,3]),('plus_hv',[0,1,3,4])]:
        # Same initial sensor information at t=0 for all configurations, but only selected channels in objective.
        r,p,rr=fit('M5_two_windings',u[:cut],y[:cut],dt,idx,starts=3)
        # Reset only the two common observed states for fair comparison of the calibration information.
        tr,te=replay('M5_two_windings',p,u,y,dt,cut,[0,1]);s=np.linalg.svd(r.jac,compute_uv=False)
        details[label]=dict(condition=float(s[0]/s[-1]),relative_rank_1e_6=int(sum(s>s[0]*1e-6)),parameters=dict(zip(names('M5_two_windings'),p.tolist())),success=bool(r.success))
        for i in [0,1,3,4]:rows.append(dict(configuration=label,target=TARGETS[i],used_in_fit=i in idx,**metrics(te[1:,i],y[cut+1:,i])))
    pd.DataFrame(rows).to_csv(out/'ablation.csv',index=False);(out/'ablation.json').write_text(json.dumps(details,indent=2));print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
