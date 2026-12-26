import importlib.util
from pathlib import Path
import pandas as pd
import pytest

p=Path(__file__).resolve().parents[1]/"development"/"gt230"/"annual_closure.py"
spec=importlib.util.spec_from_file_location("gt230_annual_closure",p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def sample():
    return pd.DataFrame(dict(h=[0,1,2],ens=[2.,0.,3.],charge=[1.,1.,0.],
                             discharge=[0.,0.,.95],soc=[.95,1.9,.9]))

def test_boundary_energy_ledger():
    w,s,a=m.balance(sample(),1)
    assert w["ENS_MWh"]==2 and s["ENS_MWh"]==3 and a["ENS_MWh"]==5
    assert s["start_SOC_MWh"]==.95 and s["end_SOC_MWh"]==.9
    assert a["conversion_loss_MWh"]==pytest.approx(.15)
    assert s["SOC_balance_residual_MWh"]==pytest.approx(0)

def test_reject_broken_ledger_and_boundary():
    x=sample();x.loc[2,"soc"]=1.
    with pytest.raises(AssertionError):m.balance(x,1)
    with pytest.raises(ValueError):m.balance(sample(),0)
    x=sample();x.loc[1,"h"]=4
    with pytest.raises(ValueError):m.balance(x,1)
