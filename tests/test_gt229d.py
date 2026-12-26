import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1]/"development"/"gt229d"/"severity.py"
spec = importlib.util.spec_from_file_location("gt229d_severity", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def frame():
    return pd.DataFrame(dict(h=range(6), ranked=[1,2,0,0,0,3],
                             refined=[0,0,4,0,0,0], adaptive=[0]*6))

def test_runs_censored_and_reconciled():
    r,s,_=m.evaluate(frame(),thresholds=(0.,1.),windows=(2,))
    a=r[(r["mode"]=="ranked")&(r.threshold_MWh==0.)]
    assert list(a.duration_hours)==[2,1]
    assert list(a.left_censored)==[True,False]
    assert list(a.right_censored)==[False,True]
    assert a.ENS_MWh.sum()==6.
    b=s[(s["mode"]=="ranked")&(s.threshold_MWh==1.)].iloc[0]
    assert b.hours==2 and b.ENS_in_runs_MWh==5 and b.below_threshold_ENS_MWh==1

def test_same_window_all_policies():
    _,_,p=m.evaluate(frame(),thresholds=(0.,),windows=(2,7))
    v=p[p.selecting_mode=="refined"].set_index("mode")
    assert v.start_scored_hour.nunique()==1
    assert v.loc["refined","ENS_MWh"]==4
    assert v.loc["ranked","ENS_MWh"]==2
    assert v.loc["ranked","candidate_own_peak_MWh"]==3
    assert set(p.window_hours)=={2}

def test_reject_gap_and_nan():
    a=frame();a.loc[3,"h"]=4
    with pytest.raises(ValueError): m.evaluate(a)
    a=frame();a.loc[3,"ranked"]=np.nan
    with pytest.raises(ValueError): m.evaluate(a)

def test_coverage_counts_completed_and_remaining():
    p=path.parent/"scenario_coverage.py"
    spec=importlib.util.spec_from_file_location("gt229d_coverage",p)
    c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    a=c.count_coverage([1,1,2,2],{"event":[True,False,True,True]},3)
    assert list(a.total_hours)==[1,2]
    assert list(a.completed_hours)==[1,1]
    assert list(a.remaining_hours)==[0,1]
    with pytest.raises(ValueError):
        c.count_coverage([1,1],{"event":[True]},1)

def test_rolling_numerical_ties_select_earliest():
    a=frame()
    a["ranked"]=[1.,0.,1.+1e-10,0.,0.,0.]
    _,_,p=m.evaluate(a,thresholds=(0.,),windows=(1,))
    assert p[p.selecting_mode=="ranked"].start_scored_hour.eq(0).all()
