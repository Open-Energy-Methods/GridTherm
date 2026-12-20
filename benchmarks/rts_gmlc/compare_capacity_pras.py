"""Screen individual PRAS candidate risk estimates; not capacity-root validation."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
p=Path(sys.argv[1]);a=pd.read_csv(p/'pras_capacity_results.csv');b=pd.read_csv(p/'pras_cases.csv');keys=['scale','resource','case','model','load_shift_mw'];z=a.merge(b,on=keys,suffixes=('','_input'),validate='one_to_one');assert len(z)==len(a)==len(b)
for k in ('eue','lole'):
    np.testing.assert_allclose(z['exact_'+k],z['exact_'+k+'_input'],rtol=1e-10,atol=1e-9)
    assert np.isfinite(z[[k,k+'_se']]).all().all() and (z[k+'_se']>=0).all()
    z[k+'_z']=(z[k]-z['exact_'+k])/z[k+'_se'].replace(0,np.nan)
    z[k+'_status']=np.where(z[k+'_se']==0,'unresolved_zero_variance',np.where(z[k+'_z'].abs()<=3,'within_3se','investigate'))
z.to_csv(p/'capacity_comparison.csv',index=False);print(z[keys+['eue_z','eue_status','lole_z','lole_status']].to_string(index=False));print('Unique simulated configurations:',z[['scale','model','load_shift_mw']].drop_duplicates().shape[0]);print('Risk-at-candidate screening only; not independent stochastic root validation.')
