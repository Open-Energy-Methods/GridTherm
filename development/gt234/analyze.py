"""Audit complete blocks before calculating weather-block intervals."""
import csv
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
compare = runpy.run_path(str(HERE.parent / "gt233/compare.py"))["compare"]


def analyze(rows):
    seeds = list(range(45907, 45923, 2))
    if len(rows) != 48 or sorted({int(r["seed"]) for r in rows}) != seeds:
        raise ValueError("unexpected campaign population")
    if len({r["common_sha"] for r in rows}) != 8:
        raise ValueError("expected eight distinct input blocks")
    data = []
    for seed in seeds:
        block = [r for r in rows if int(r["seed"]) == seed]
        data.extend(dict(seed=seed, **p) for p in compare(block, seed))
    pairs = pd.DataFrame(data)
    draws = np.random.default_rng(234).integers(0, 8, (20000, 8))
    summary = []
    for mode, group in pairs.groupby("mode"):
        blocks = group.groupby("seed").mean(numeric_only=True)
        for metric, series in blocks.items():
            samples = series.to_numpy()[draws].mean(axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
            summary.append(dict(mode=mode, metric=metric, mean=series.mean(),
                                low=lo, high=hi, min_delta=series.min(),
                                max_delta=series.max(), max_seed=series.idxmax()))
    return pairs, pd.DataFrame(summary)


if __name__ == "__main__":
    folder = Path("cache234")
    with (folder / "campaign.csv").open(newline="") as stream:
        pairs, summary = analyze(list(csv.DictReader(stream)))
    pairs.to_csv(folder / "paired.csv", index=False)
    summary.to_csv(folder / "summary.csv", index=False)
