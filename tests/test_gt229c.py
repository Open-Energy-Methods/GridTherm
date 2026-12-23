import importlib.util
from pathlib import Path
import numpy as np
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/"development"/"gt229c"/"stratified.py"
    spec=importlib.util.spec_from_file_location("gt229c_stratified",path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_topology_masks_disjoint_and_complete():
    m=module()
    r=m.make_masks([25,30,31,20],[30,40,50,45],[[1,1],[1,1],[0,1],[0,0]],
                   [False,True,False,True],[100,108,108.1,109],30,45)
    assert r["normal_topology"].tolist()==[True,False,False,False]
    assert r["line_outage_no_transformer_outage"].tolist()==[False,True,False,False]
    assert r["transformer_outage"].tolist()==[False,False,True,True]
    assert r["ranked_hot_above_108C"].tolist()==[False,False,True,True]
    assert r["ambient_top_decile_full_input"].tolist()==[False,True,True,False]

def test_reject_misaligned_inputs():
    m=module()
    with pytest.raises(AssertionError):
        m.make_masks([1,2],[3],[[1,1],[1,1]],[False,False],[99,100],2,3)
