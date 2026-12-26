"""Audit-side regression checks, separate from the dispatch implementation."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from gridtherm.thermal_gt225 import thermal
from gridtherm.thermal_gt226 import experiment_inputs
from gridtherm.cigre_gt227 import inputs
from gridtherm.cigre_gt228 import replay_mpc


def load_audit():
    path=Path(__file__).resolve().parents[1]/"development"/"gt229"/"audit.py"
    spec=importlib.util.spec_from_file_location("gt229_audit",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_endpoint_envelope():
    m=load_audit()
    rng=np.random.default_rng(229)
    for _ in range(500):
        x=np.array([rng.uniform(-20,94),rng.uniform(0,40)])
        k=rng.uniform(0,1.3);a=rng.uniform(-25,40);on=bool(rng.integers(2))
        end,peak=m.envelope(x,k,a,on)
        np.testing.assert_allclose(np.r_[end,peak],thermal(*x,k,a,on,1.08,1.10),
                                   rtol=0,atol=1e-10)


def test_independent_observer_tamper_detection():
    m=load_audit()
    d,g,t,a=inputs("hot","none",hours=12)[:4]
    sensor=experiment_inputs(45900,"stress",len(a),0)
    f=pd.DataFrame(replay_mpc(d,g,t,a,sensor,"adaptive",warm=0))
    result=m.observer_check(f,a,t,sensor)
    assert result["independent_upper_under_K"]<1e-7
    f.loc[5,"upper_oil0"]+=0.1
    import pytest
    with pytest.raises(AssertionError):
        m.observer_check(f,a,t,sensor)


def test_segments():
    m=load_audit()
    np.testing.assert_array_equal(m.event_segments(np.array([0,0,1,1,2,0,0])),
                                  [0,0,1,1,2,3,3])
