"""GT-223. Fixed production budget, independent of the archived pilot."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t
from gridtherm.cigre_chronological_is import run_is, stratified


def allocate(pilot, n=128, floor=8):
    sd = pilot.groupby("stratum").eens.std()
    p = pilot.p.iloc[0]
    fraction = p * sd[1] / ((1 - p) * sd[0] + p * sd[1])
    return int(np.clip(round(n * fraction), floor, n - floor))


def sample(task):
    rep, group = task
    path = Path("annual_cache") / f"{rep}_{group}.csv"
    if not path.exists():
        r = run_is(rep, group)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame([r]).to_csv(tmp, index=False)
        tmp.replace(path)
    return pd.read_csv(path)


def main():
    out = Path(__file__).parent
    pilot = pd.read_csv("results/v070b/conditional_annual.csv")
    n = 128
    k = allocate(pilot, n)
    tasks = [(20000 + i, int(i < k)) for i in range(n)] + [
        (30000 + i, -1) for i in range(n)
    ]
    Path("annual_cache").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        frame = pd.concat(pool.map(sample, tasks), ignore_index=True)
    if list(zip(frame.rep, frame.stratum)) != tasks or frame.violations.any():
        raise ValueError("bad production data")
    cond = frame[frame.stratum >= 0]
    if not np.all((cond.both_down >= 24) == cond.stratum.astype(bool)):
        raise ValueError("wrong stratum")
    frame.to_csv(out / "annual.csv", index=False)
    stats = stratified(cond)
    for i, r in stats.iterrows():
        x = frame.loc[frame.stratum == -1, r.metric]
        se = x.sem()
        half = se * t.ppf(0.975, n - 1)
        for key, val in dict(
            ordinary=x.mean(),
            ordinary_se=se,
            ordinary_low=x.mean() - half,
            ordinary_high=x.mean() + half,
            variance_ratio=(r.se / se) ** 2,
            severe_contribution=r.prob * r.mean1,
        ).items():
            stats.loc[i, key] = val
    stats.to_csv(out / "stats.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
