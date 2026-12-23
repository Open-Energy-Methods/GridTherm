"""Full-year accounting and paired comparisons for the immutable primary path."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229"))
from audit import case_inputs,experiment_inputs,read_mode,SEED,MODES
from gridtherm.cigre_der import ETA

def balance(frame,warm,eta=ETA):
    if not 0<warm<len(frame) or not np.array_equal(frame.h,np.arange(len(frame))):
        raise ValueError("invalid chronological boundary")
    x=frame[["ens","charge","discharge","soc"]].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x<-1e-7).any(): raise ValueError("invalid energy record")
    rows=[]
    for name,start,stop in (("warmup",0,warm),("scored",warm,len(frame)),("whole",0,len(frame))):
        f=frame.iloc[start:stop]
        initial=float(frame.soc.iloc[start-1]) if start else 0.
        final=float(f.soc.iloc[-1])
        ch=float(f.charge.sum()); ds=float(f.discharge.sum())
        residual=(final-initial)-(eta*ch-ds/eta)
        loss=(1-eta)*ch+(1/eta-1)*ds
        np.testing.assert_allclose(residual,0,atol=1e-7,rtol=0)
        np.testing.assert_allclose(ch-ds-(final-initial),loss,atol=1e-7,rtol=0)
        rows.append(dict(period=name,hours=len(f),ENS_MWh=float(f.ens.sum()),
                         start_SOC_MWh=initial,end_SOC_MWh=final,charge_MWh=ch,
                         discharge_MWh=ds,conversion_loss_MWh=loss,
                         SOC_balance_residual_MWh=residual,
                         ENS_net_SOC_credit_sensitivity_MWh=float(f.ens.sum())-eta*(final-initial)))
    for field in ("hours","ENS_MWh","charge_MWh","discharge_MWh","conversion_loss_MWh",
                  "ENS_net_SOC_credit_sensitivity_MWh"):
        np.testing.assert_allclose(rows[0][field]+rows[1][field],rows[2][field],atol=1e-7,rtol=0)
    return rows

def analyze():
    inp=case_inputs("annual","full",SEED)
    d,g,t,a,c,warm=inp
    sensor=experiment_inputs(SEED,"stress",len(a),warm)
    s=pd.read_csv(OUT.parent/"gt229"/"summary.csv").set_index("mode")
    assert s.complete_year.all() and s.hours.eq(8760).all() and s.matched_hours.eq(9480).all()
    ledger=[]
    for mode in MODES:
        f=read_mode(mode,SEED,inp,sensor,"saved")
        assert len(f)==9480 and np.array_equal(f.score,np.arange(9480)>=warm)
        rows=balance(f,warm)
        np.testing.assert_allclose(rows[1]["ENS_MWh"],s.loc[mode,"ens"],atol=1e-7,rtol=0)
        np.testing.assert_allclose(rows[2]["ENS_MWh"],s.loc[mode,"all_ens"],atol=1e-7,rtol=0)
        np.testing.assert_allclose(rows[1]["start_SOC_MWh"],s.loc[mode,"start_soc"],atol=1e-7,rtol=0)
        np.testing.assert_allclose(rows[1]["end_SOC_MWh"],s.loc[mode,"end_soc"],atol=1e-7,rtol=0)
        ledger.extend(dict(mode=mode,**r) for r in rows)
    l=pd.DataFrame(ledger)
    l.to_csv(OUT/"annual_energy_ledger.csv",index=False)
    m=pd.read_csv(OUT.parent/"gt229"/"month.csv")
    assert set(m.month)==set(range(1,13))
    assert m.groupby("mode").hours.sum().eq(8760).all()
    for mode in MODES:
        np.testing.assert_allclose(m.loc[m["mode"]==mode,"ENS"].sum(),s.loc[mode,"ens"],atol=1e-7,rtol=0)
    p=m.pivot(index="month",columns="mode",values="ENS")
    for mode in ("refined","adaptive"):
        p[mode+"_minus_ranked"]=p[mode]-p.ranked
        p[mode+"_cumulative_delta"]=p[mode+"_minus_ranked"].cumsum()
    p.to_csv(OUT/"monthly_paired_ens.csv")
    result=[]
    for mode in MODES:
        z=s.loc[mode]
        r=s.loc["ranked"]
        result.append(dict(mode=mode,annual_ENS_MWh=z.ens,annual_ENS_pct_demand=100*z.ens/z.demand_MWh,
                           ENS_delta_MWh=z.ens-r.ens,ENS_reduction_pct=100*(r.ens-z.ens)/r.ens,
                           shortage_hours=z.lole,peak_hot_C=z.hot,peak_oil_C=z.oil,
                           battery_discharge_MWh=z.discharge,thermal_margin_violations=z.over_margin,
                           whole_ENS_MWh=z.all_ens,whole_ENS_delta_MWh=z.all_ens-r.all_ens,
                           scored_SOC_credit_sensitivity_MWh=z.ens_boundary_credit_sensitivity))
    result=pd.DataFrame(result)
    result.to_csv(OUT/"annual_controller_comparison.csv",index=False)
    print(result.to_string(index=False))
    print(l.to_string(index=False))
    return result,l

if __name__=="__main__":
    analyze()
