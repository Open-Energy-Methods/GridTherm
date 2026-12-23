"""Separate pre-event, contingency and recovery ENS, with paired seeds."""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import t
from gridtherm.cigre_a4 import SEEDS, CONFIG


def main():
    out = Path(__file__).parent
    a = pd.read_csv(out / "hourly.csv.gz")
    a = a[a.seed.isin(SEEDS["holdout"]) & (a.config != "warm")].copy()
    a["window"] = pd.cut(
        a.h, [23, 27, 35, 41, 47], labels=["pre", "event", "post", "terminal"]
    )
    a["charge"] = a.ch_b0 + a.ch_b1
    a["discharge"] = a.dis_b0 + a.dis_b1
    a["end_soc"] = a.soc_b0 + a.soc_b1
    x = (
        a.groupby(["event", "seed", "config", "window"], observed=True)
        .agg(
            ens=("ens", "sum"),
            charge=("charge", "sum"),
            discharge=("discharge", "sum"),
            end_soc=("end_soc", "last"),
        )
        .reset_index()
    )
    x.to_csv(out / "windows.csv", index=False)
    rows = []
    for (event, window), block in x.groupby(["event", "window"], observed=True):
        pivot = block.pivot(index="seed", columns="config", values="ens")
        for left, right in zip(CONFIG, list(CONFIG)[1:]):
            y = pivot[left] - pivot[right]
            half = t.ppf(0.975, len(y) - 1) * y.sem()
            rows.append(
                dict(
                    event=event,
                    window=window,
                    base=left,
                    change=right,
                    saved=y.mean(),
                    low=y.mean() - half,
                    high=y.mean() + half,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(out / "window_effects.csv", index=False)
    print(
        result[
            (result.window == "event")
            | (result.event.eq("none") & result.change.eq("larger_e"))
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        x[x.window == "event"]
        .groupby(["event", "config"])
        .mean(numeric_only=True)
        .round(3)
    )


if __name__ == "__main__":
    main()
