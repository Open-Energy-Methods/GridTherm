"""Research runner. Prefix-only MPC and GT-226 ranked comparator."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import gzip
import json
import numpy as np
import pandas as pd
from gridtherm.cigre_gt227 import inputs
from gridtherm.cigre_gt228 import replay_mpc
from gridtherm.thermal_gt226 import dispatch, experiment_inputs
from gridtherm.thermal_gt224 import gains_for
from gridtherm.cigre_reliability_refine import (
    trajectory,
    matrices,
    topology,
    WARM,
    HOURS,
)

OUT = Path(__file__).parent
TRAIN = [("window",str(day),seed) for seed in (45600,45601) for day in (20,200)]
HOLDOUT = [("window",str(day),seed) for seed in range(45800,45804) for day in (45,225)]
JOBS = HOLDOUT
MODES = ["refined", "adaptive", "ranked"]


def case_inputs(kind, event, seed):
    if kind == "hot":
        d, g, _, a, _ = inputs("hot", "none", seed=seed, hours=48)
        tops = inputs("hot", event, seed=seed, hours=48)[2]
        return d, g, tops, a, None, 24
    a, d, g, codes, *_ = trajectory(seed, "shared_weather")
    if kind == "window":
        start = WARM + int(event) * 24 - 24
        sl = slice(start, start + 96)
        a, d, g, codes = [x[sl] for x in (a, d, g, codes)]
        warm = 24
    else:
        warm = WARM
    return d, g, [topology(int(c)) for c in codes], a, codes, warm


def study(job):
    kind, event, seed, mode = job
    path = Path("cache228") / f"{kind}_{event}_{seed}_{mode}.csv.gz"
    if path.exists():
        return str(path)
    d, g, t, a, c, warm = case_inputs(kind, event, seed)
    regime = "stress" if seed % 2 == 0 else "sampled"
    sensor = experiment_inputs(seed, regime, len(a), warm)
    if kind != "annual":
        sensor[-1][warm + 5 : warm + 17, :] = -1
    if mode == "ranked":
        f, s, k, z, truth = dispatch(
            gains_for(seed, -2),
            *sensor,
            0,
            1.0,
            a,
            d,
            g,
            *matrices(c),
            True,
            True,
            np.array([4, 9]),
            warm,
            0.0,
            0,
            0.0,
            True,
            True,
        )
        assert not f[:, 9].any() and z[:, [2, 10]].max() < 1e-7 and not z[:, 5].any()
        assert z[:, 0].max() < 94 + 1e-7 and z[:, 1].max() < 109 + 1e-7
        df = pd.DataFrame(
            dict(
                h=np.arange(len(a)),
                mode=mode,
                score=np.arange(len(a)) >= warm,
                ens=f[:, 0],
                oil=z[:, 0],
                hot=z[:, 1],
                over=z[:, 5] > 0,
                over_margin=(z[:, 0] > 94 + 1e-7) | (z[:, 1] > 109 + 1e-7),
                ctrl_hot=f[:, 2],
                ctrl_oil=f[:, 1],
                pre_under=z[:, 10],
                post_under=z[:, 2],
                soc=f[:, 8],
                charge=f[:, 6],
                discharge=f[:, 7],
                status="ranked",
                seconds=0.0,
            )
        )
        for j in range(14):
            df[f"p{j+1}"] = s[:, j].real
            df[f"q{j+1}"] = s[:, j].imag
        for j in range(2):
            df[f"curr{j}"] = k[:, j]
            df[f"k{j}"] = f[:, 13 + j]
            df[f"true_oil{j}"] = truth[1:, j, 0]
            df[f"true_grad{j}"] = truth[1:, j, 1]
    else:
        # Annual paths checkpoint every seven days; only matching source/input
        # fingerprints are accepted. Final CSV is still independently audited.
        prefix = None
        callback = None
        if kind == "annual":
            cp = path.with_suffix(".checkpoint.json.gz")
            key = hashlib.sha256()
            for source in sorted(Path("src/gridtherm").glob("*.py")):
                key.update(source.read_bytes())
            key.update(Path(__file__).read_bytes())
            key.update(str(job).encode())
            for arr in (d,g,a,c,*sensor):
                key.update(np.ascontiguousarray(arr).tobytes())
            fingerprint=key.hexdigest()
            if cp.exists():
                with gzip.open(cp,"rt") as fp:
                    saved=json.load(fp)
                if saved["fingerprint"] != fingerprint:
                    raise RuntimeError("annual checkpoint fingerprint mismatch")
                prefix=saved["rows"]
            def callback(rows):
                temp=cp.with_suffix(".tmp")
                with gzip.open(temp,"wt") as fp:
                    json.dump(dict(fingerprint=fingerprint,rows=rows),fp,
                              default=lambda x:x.item(),allow_nan=False)
                temp.replace(cp)
        df = pd.DataFrame(replay_mpc(d, g, t, a, sensor, mode, warm=warm,
                                     prefix=prefix, checkpoint=callback))
    df["kind"] = kind
    df["event"] = event
    df["seed"] = seed
    df["regime"] = regime
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    return str(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--annual", type=int, nargs="*")
    p.add_argument("--training", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.annual is not None and a.training:
        p.error("choose training or annual")
    cases = TRAIN if a.training else JOBS if a.annual is None else [("annual","full",r) for r in a.annual]
    modes = ["refined","adaptive_low","reserve_only","adaptive"] if a.training else MODES
    if a.annual is not None:
        modes = ["adaptive","refined","ranked"]
    jobs = [(k,e,s,m) for k,e,s in cases for m in modes]
    Path("cache228").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, path in enumerate(pool.map(study, jobs)):
            print(i + 1, len(jobs), path, flush=True)
    data = pd.concat(
        [
            pd.read_csv(Path("cache228") / f"{k}_{e}_{s}_{m}.csv.gz")
            for k, e, s, m in jobs
        ],
        ignore_index=True,
    )
    data.to_csv(
        OUT / ("training.csv.gz" if a.training else "episodes.csv.gz" if a.annual is None else "annual.csv.gz"),
        index=False,
        compression=dict(method="gzip", mtime=0),
    )
