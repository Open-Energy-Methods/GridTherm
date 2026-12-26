"""Research runner. Prefix-only MPC and GT-226 ranked comparator."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from gridtherm.cigre_gt227 import replay_mpc, inputs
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
JOBS = [
    ("hot", str(event), seed)
    for seed in range(45500, 45502)
    for event in ("none", "T1", "line")
] + [("window", str(day), seed) for seed in range(45600, 45604) for day in (20, 200)]
MODES = ["fixed", "blind", "observed"]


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
    path = Path("cache227") / f"{kind}_{event}_{seed}_{mode}.csv.gz"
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
        df = pd.DataFrame(replay_mpc(d, g, t, a, sensor, mode, warm=warm))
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
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    cases = JOBS if a.annual is None else [("annual", "full", r) for r in a.annual]
    jobs = [
        (kind, e, s, m)
        for kind, e, s in cases
        for m in MODES + (["ranked"] if kind != "hot" else [])
    ]
    Path("cache227").mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for i, path in enumerate(pool.map(study, jobs)):
            print(i + 1, len(jobs), path, flush=True)
    data = pd.concat(
        [
            pd.read_csv(Path("cache227") / f"{k}_{e}_{s}_{m}.csv.gz")
            for k, e, s, m in jobs
        ],
        ignore_index=True,
    )
    data.to_csv(
        OUT / ("episodes.csv.gz" if a.annual is None else "annual.csv.gz"),
        index=False,
        compression=dict(method="gzip", mtime=0),
    )
