import importlib.util
from pathlib import Path
import pandas as pd
import pytest


def module(name, tmp_path):
    p=Path(__file__).resolve().parents[1]/"development"/"gt229"/(name+".py")
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT=tmp_path
    return mod


def test_paired_metric_threshold_and_aggregate(tmp_path):
    h=pd.DataFrame(dict(h=[0,1,2],ranked=[2.,0.,0.],
                        refined=[1.,.02,0.],adaptive=[1.5,0.,.03]))
    h.to_csv(tmp_path/"paired_hourly.csv.gz",index=False)
    rows=[]
    for mode in ("ranked","refined","adaptive"):
        for episode,group in ((0,h.iloc[:2]),(1,h.iloc[2:])):
            rows.append(dict(mode=mode,episode=episode,hours=len(group),
                             ENS=group[mode].sum()))
    pd.DataFrame(rows).to_csv(tmp_path/"episode.csv",index=False)
    s=module("paired_analysis",tmp_path).analyze()
    r=s[(s["mode"]=="refined")&(s.threshold_MWh==1e-6)].iloc[0]
    assert r.both_shortage==1 and r.mpc_only_shortage==1
    assert r.overall_ENS_delta==pytest.approx(-.98)
    r=s[(s["mode"]=="refined")&(s.threshold_MWh==.1)].iloc[0]
    assert r.mpc_only_shortage==0


def test_gate_rejects_prefix_as_full_year(tmp_path):
    summary=pd.DataFrame(dict(mode=["ranked","refined","adaptive"],seed=45900,
        matched_hours=840,hours=120,complete_year=False,over_margin=0,
        pre_under=0.,post_under=0.))
    summary.to_csv(tmp_path/"summary.csv",index=False)
    pd.DataFrame(dict(seed=[45900,45901,45902,45903],hours=8760)).to_csv(tmp_path/"ranked_panel.csv",index=False)
    m=module("gate",tmp_path)
    assert m.gate()["primary_annual_comparison"]=="INCOMPLETE"
    summary["complete_year"]=True
    summary.to_csv(tmp_path/"summary.csv",index=False)
    with pytest.raises(AssertionError):
        m.gate()
