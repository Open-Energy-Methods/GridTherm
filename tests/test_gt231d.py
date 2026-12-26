import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'development'/'gt231d'))
from strata import summarize

def fixture():
    f=pd.DataFrame(dict(h=[0,1,2],ranked=[4.,0.,1.],refined=[1.,1.,0.],adaptive=[2.,0.,1.]))
    m={k:np.array(v,dtype=bool) for k,v in dict(all_hours=[1,1,1,1],normal=[1,0,0,1],transformer_outage=[0,1,0,0],line_only_outage=[0,0,1,0],ambient_top_decile=[0,0,0,1],demand_top_decile=[1,1,0,0]).items()}
    return f,m

def test_stratum_partition_reconciles():
    f,m=fixture();v=pd.DataFrame(summarize(f,m,45901,'cumulative'));r=v[(v['mode']=='ranked')].set_index('stratum')
    assert r.loc['all_hours','ENS_MWh']==5 and r.loc['normal','ENS_MWh']==4 and r.loc['line_only_outage','ENS_MWh']==1

def test_empty_stratum_is_not_zero_risk():
    f,m=fixture();v=pd.DataFrame(summarize(f,m,45901,'cumulative'));r=v[v.stratum=='ambient_top_decile'];assert (r.observed_stratum_hours==0).all() and r.shortage_fraction.isna().all()

def test_bad_partition_rejected():
    f,m=fixture();m['normal'][1]=True
    with pytest.raises(ValueError):summarize(f,m,45901,'cumulative')

def test_incremental_strata_alignment():
    f,m=fixture();v=pd.DataFrame(summarize(f.iloc[1:],m,45901,'new_interval',1));r=v[(v['mode']=='ranked')].set_index('stratum');assert r.loc['all_hours','ENS_MWh']==1 and r.loc['normal','observed_stratum_hours']==0
