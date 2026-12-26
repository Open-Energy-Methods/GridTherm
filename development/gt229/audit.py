"""GT-229: independently replay and attribute complete or matched-prefix paths.

Run from repository root with PYTHONPATH=src. No policy fitting occurs here.
"""
from pathlib import Path
import sys
import argparse
import gzip
import json
import hashlib
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "gt228"))
from run import case_inputs
import cache_integrity as cache
from report import verify, independent_bus_check
from gridtherm.cigre_mv import circuit
from gridtherm.thermal_gt226 import experiment_inputs
from gridtherm.network_dispatch import K_MAX, ETA

SEED = 45900
MODES = ("ranked", "refined", "adaptive")


def envelope(x, k, ambient, available):
    """Independent quarter-hour interval endpoint maximum, per transformer.

    Uses both rate endpoints, not the controller's sign-selected rate function.
    Returns end state and a continuous-in-time componentwise interval peak.
    """
    x = np.asarray(x, dtype=float).copy()
    equilibrium = np.array([
        ambient + (1.08 * 60 * ((1 + 8.67 * k * k) / 9.67)**0.8 if available else 0),
        1.10 * 1.1 * 16.4 * k**1.6 if available else 0,
    ])
    rate = np.exp(-15 / np.array([[135., 6.], [225., 10.]]))
    peak = np.array([x[0],x.sum()])
    for _ in range(4):
        next_state = np.max(equilibrium + (x-equilibrium)*rate, axis=0)
        bound = np.maximum(x,next_state)
        peak = np.maximum(peak,[bound[0],bound.sum()])
        x = next_state
    return x,peak


def observer_check(f, a, tops, sensor):
    params, offset, bias, noise, latency = sensor
    n=len(f)
    current=f[["curr0","curr1"]].to_numpy()
    truth=np.empty((n+1,2,2))
    base=np.array([60*((1+8.67*.55**2)/9.67)**.8,1.1*16.4*.55**1.6])
    truth[0]=params[:,:2]*base+offset
    truth[0,:,0]+=a[0]
    for j in range(2):
        truth[1:,j]=f[[f"true_oil{j}",f"true_grad{j}"]]
    state=np.tile(base*[1.08,1.10]+[a[0]+5,2],(2,1))
    stamps=np.full(2,-1)
    recorded=np.stack([f[[f"upper_oil{j}",f"upper_grad{j}"]].to_numpy()
                       for j in range(2)],axis=1)
    peak=np.empty((n,2))
    worst=0.
    accepted=0
    for h in range(n):
        for j in range(2):
            lag=latency[h,j]
            stamp=h-lag
            if lag>=0 and stamp>stamps[j]:
                assert 0<=stamp<=h
                z=truth[stamp,j]+bias[j]+noise[stamp,j]+2
                z[1]=max(0.,z[1])
                for old in range(stamp,h):
                    z,_=envelope(z,current[old,j],a[old],tops[old].transformers[j])
                state[j]=np.minimum(state[j],z)
                stamps[j]=stamp
                accepted+=1
        worst=max(worst,float(np.max(truth[h]-state)))
        p=[]
        for j in range(2):
            state[j], b=envelope(state[j],current[h,j],a[h],tops[h].transformers[j])
            p.append(b)
        peak[h]=np.max(p,axis=0)
        np.testing.assert_allclose(state,recorded[h],atol=2e-6,rtol=0)
        worst=max(worst,float(np.max(truth[h+1]-state)))
    np.testing.assert_allclose(peak,f[["ctrl_oil","ctrl_hot"]],atol=2e-6,rtol=0)
    assert worst<1e-7
    return dict(observer_updates=accepted,independent_upper_under_K=worst,
                max_upper_trace_error_K=float(np.max(abs(state-recorded[-1]))))


def fingerprint(job, d,g,a,c,sensor):
    key=hashlib.sha256()
    for source in sorted(Path("src/gridtherm").glob("*.py")):
        key.update(source.read_bytes())
    key.update((OUT.parent/"gt228"/"run.py").read_bytes())
    key.update(str(job).encode())
    for arr in (d,g,a,c,*sensor):
        key.update(np.ascontiguousarray(arr).tobytes())
    return key.hexdigest()


def read_mode(mode, seed, inputs, sensor, source):
    d,g,t,a,c,warm=inputs
    job=("annual","full",seed,mode)
    stem=f"annual_full_{seed}_{mode}"
    if source=="saved":
        fpath=OUT/(stem+".csv.gz")
    else:
        fpath=Path("cache228")/(stem+".csv.gz")
    if source=="cache":
        key=cache.identity(job,inputs,sensor,OUT.parent/"gt228"/"run.py")
        if fpath.exists() or cache.marker(fpath).exists():
            return cache.read(fpath,key,job,len(a),warm)
        if mode=="ranked":
            raise FileNotFoundError(fpath)
        cp=fpath.with_suffix(".checkpoint.json.gz")
        df=pd.DataFrame(cache.resume(cp,key,job,len(a),warm))
        return df.assign(kind="annual",event="full",seed=seed,
                         regime="stress" if seed%2==0 else "sampled")
    if fpath.exists():
        df=pd.read_csv(fpath,dtype={"event":str})
    elif mode=="ranked" and seed==SEED:
        df=pd.read_csv(OUT.parent/"gt228"/"annual_ranked_45900.csv.gz",dtype={"event":str})
    else:
        cp=(OUT/"checkpoints" if source=="saved" else Path("cache228"))/(stem+".csv.checkpoint.json.gz")
        with gzip.open(cp,"rt") as fp:
            obj=json.load(fp)
        assert obj["fingerprint"]==fingerprint(job,d,g,a,c,sensor), "checkpoint fingerprint differs"
        df=pd.DataFrame(obj["rows"])
        df["kind"]="annual"
        df["event"]="full"
        df["seed"]=seed
        df["regime"]="stress" if seed%2==0 else "sampled"
    assert (df["mode"]==mode).all() and (df["seed"]==seed).all()
    assert np.array_equal(df.h,np.arange(len(df)))
    return df


def event_segments(code):
    """Consecutive identical topology codes, including normal runs."""
    return np.cumsum(np.r_[True,code[1:]!=code[:-1]])-1


def audit(seed=SEED,source="cache",allow_prefix=False):
    if not __debug__:
        raise RuntimeError("Run the physical audit without Python optimization")
    inputs=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inputs
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    frames={m:read_mode(m,seed,inputs,sensor,source) for m in MODES}
    n=min(map(len,frames.values()))
    if n!=len(a) and not allow_prefix:
        raise RuntimeError(f"incomplete annual comparison: {n}/{len(a)} matched hours")
    assert n>warm
    # Match the identical chronological prefix. The actual simulated forecasts
    # always used the full-year path; only post-processing truncates records.
    orig_audit_case=verify.__globals__["case_inputs"]
    orig_sensor=verify.__globals__["experiment_inputs"]
    orig_bus_case=independent_bus_check.__globals__["case_inputs"]
    cropped=(d[:n],g[:n],t[:n],a[:n],c[:n],warm)
    verify.__globals__["case_inputs"]=lambda *args:cropped
    verify.__globals__["experiment_inputs"]=lambda *args:sensor
    independent_bus_check.__globals__["case_inputs"]=lambda *args:cropped
    con=np.array([np.isin(np.arange(1,15),circuit(top).ids) for top in t[:n]])
    av=np.array([top.transformers for top in t[:n]])
    disconnected=((~con)*d[:n].real).sum(1)
    category=np.select([(~av).any(1)&np.array([bool(x.failed_lines) for x in t[:n]]),
                        (~av).any(1),
                        np.array([bool(x.failed_lines) for x in t[:n]])],
                       ["transformer_and_line","transformer","line"],default="normal")
    results=[]; by_hour=[]
    try:
        for mode,df in frames.items():
            f=df.iloc[:n].reset_index(drop=True)
            assert np.array_equal(f.score,np.arange(n)>=warm)
            r=verify(f,"annual","full",seed,mode)
            if mode!="ranked":
                independent_bus_check(f,"annual","full",seed)
                r.update(observer_check(f,a,t,sensor))
                np.testing.assert_allclose(f.demand,d[:n].real.sum(1),rtol=0,atol=1e-7)
                for j in range(2):
                    assert f[f"ch{j}"].between(-1e-7,1+1e-7).all()
                    assert f[f"dis{j}"].between(-1e-7,1+1e-7).all()
                    assert not ((f[f"ch{j}"]>1e-7)&(f[f"dis{j}"]>1e-7)).any()
                assert np.all(f[["k0","k1"]].to_numpy()<=K_MAX*av+1e-7)
            assert np.all(f.ens>=disconnected-1e-6)
            score=f.iloc[warm:]
            r.update(complete_year=n==len(a),matched_hours=n,
                     demand_MWh=d[warm:n].real.sum(),disconnect_ENS=disconnected[warm:].sum(),
                     connected_ENS=score.ens.sum()-disconnected[warm:].sum(),
                     charge_MWh=score.charge.sum(),battery_discharge_MWh=score.discharge.sum(),
                     equivalent_full_discharge_cycles=score.discharge.sum()/6.,
                     net_boundary_energy_MWh=ETA*(r["end_soc"]-r["start_soc"]),
                     ens_boundary_credit_sensitivity=r["ens"]-ETA*(r["end_soc"]-r["start_soc"]),
                     hours_hot_headroom_lt_1K=int((score.hot>108).sum()),
                     hours_oil_headroom_lt_1K=int((score.oil>93).sum()),
                     max_hourly_ENS=score.ens.max(),
                     wall_seconds_per_hour=f.seconds.mean() if mode!="ranked" else np.nan,
                     shortened_hours=int(f.status.str.startswith("shortened").sum()),
                     refined_hours=int(f.status.str.endswith("_refined").sum()),
                     repair_hours=int(f.status.str.contains("_repair").sum()))
            results.append(r)
            h=pd.DataFrame(dict(mode=mode,h=np.arange(warm,n)-warm,code=c[warm:n],
                topology=category[warm:],episode=event_segments(c[warm:n]),
                ENS=score.ens.to_numpy(),disconnected_ENS=disconnected[warm:],
                connected_ENS=score.ens.to_numpy()-disconnected[warm:],
                shortage=(score.ens.to_numpy()>1e-6).astype(int),
                hot=score.hot.to_numpy(),oil=score.oil.to_numpy(),
                battery_discharge=score.discharge.to_numpy()))
            h["month"]=(pd.Timestamp("2001-01-01")+pd.to_timedelta(h.h,unit="h")).dt.month
            by_hour.append(h)
            print("PASS",mode,n,"hours",r["ens"],flush=True)
    finally:
        verify.__globals__["case_inputs"]=orig_audit_case
        verify.__globals__["experiment_inputs"]=orig_sensor
        independent_bus_check.__globals__["case_inputs"]=orig_bus_case
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/"summary.csv",index=False)
    hourly=pd.concat(by_hour,ignore_index=True)
    for group in ("month","topology","episode"):
        agg=hourly.groupby(["mode",group]).agg(hours=("ENS","size"),ENS=("ENS","sum"),
            disconnected_ENS=("disconnected_ENS","sum"),connected_ENS=("connected_ENS","sum"),
            shortage_hours=("shortage","sum"),hot_max=("hot","max"),
            oil_max=("oil","max"),battery_discharge=("battery_discharge","sum")).reset_index()
        agg.to_csv(OUT/(group+".csv"),index=False)
    pair=hourly.pivot(index="h",columns="mode",values="ENS")
    for mode in ("refined","adaptive"):
        pair[mode+"_minus_ranked"]=pair[mode]-pair.ranked
    pair["adaptive_minus_refined"]=pair.adaptive-pair.refined
    pair.to_csv(OUT/"paired_hourly.csv.gz",compression=dict(method="gzip",mtime=0))
    print(summary.to_string(index=False),flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--source",choices=["cache","saved"],default="cache")
    p.add_argument("--allow-prefix",action="store_true")
    args=p.parse_args()
    audit(args.seed,args.source,args.allow_prefix)
