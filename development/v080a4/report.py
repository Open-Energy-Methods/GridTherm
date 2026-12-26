"""Reconstruct paired effects and cross-check hourly records from saved CSVs."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from gridtherm.cigre_a4 import (
    CONFIG,
    EVENTS,
    SEEDS,
    ETA,
    inputs,
    thermal_step,
    check,
    circuit,
    HOT_MAX,
    OIL_MAX,
    K_MAX,
)

OUT = Path(__file__).parent
KEY = ["seed", "event", "config"]


def verify(frame, seed, event, name, state):
    warm = name == "warm"
    d, g, _, a, _ = inputs("hot", "none", seed=seed, hours=48)
    tops = inputs("hot", event, seed=seed, hours=48)[2]
    rating = CONFIG["bare" if warm else name]
    hours = np.arange(24) + (0 if warm else 24)
    assert list(frame.h) == list(hours)
    assert np.isfinite(frame.select_dtypes("number")).all().all()
    np.testing.assert_allclose(frame.demand, d[hours].real.sum(1))
    np.testing.assert_allclose(frame.renew, g[hours].sum(1))
    np.testing.assert_allclose(frame.ambient, a[hours])
    assert (
        frame.ens.min() >= -1e-7
        and frame.hot.max() <= HOT_MAX + 1e-7
        and frame.oil.max() <= OIL_MAX + 1e-7
    )
    assert frame.vdiff.max() < 1e-7 and frame.balance.max() < 1e-6
    for j in range(2):
        c, b, q, s, k = [
            frame[f"{key}_b{j}"].values for key in ("ch", "dis", "q", "soc", "k")
        ]
        assert min(c.min(), b.min(), s.min(), k.min()) >= -1e-7
        assert max(c.max(), b.max()) <= rating.power + 1e-7 and (c * b).max() < 1e-7
        assert (
            np.hypot(c - b, q).max() <= rating.inverter + 1e-7
            and k.max() <= K_MAX + 1e-7
        )
        assert s.max() <= rating.energy + 1e-7 and abs(s[-1]) < 1e-7
        np.testing.assert_allclose(np.diff(np.r_[0, s]), ETA * c - b / ETA, atol=1e-7)
    for r in frame.itertuples():
        top = tops[r.h]
        inj = np.array(
            [getattr(r, f"p{i}") + 1j * getattr(r, f"q{i}") for i in range(1, 15)]
        )
        assert (
            abs(
                inj.real.sum()
                - r.demand
                + r.ens
                + r.used
                - r.ch_b0
                - r.ch_b1
                + r.dis_b0
                + r.dis_b1
            )
            < 1e-6
        )
        lim = circuit(top).limit.copy()
        lim[:4] = np.repeat([r.k_b0, r.k_b1], 2)
        v, bad = check(inj, top, lim)
        assert not bad
        peaks = []
        for j, on in enumerate(top.transformers):
            state[j], o, h = thermal_step(
                state[j], max(v["current"][2 * j : 2 * j + 2]), a[r.h], on
            )
            peaks.append([o, h])
            assert (
                max(
                    abs(
                        state[j]
                        - [getattr(r, f"oil_end{j}"), getattr(r, f"grad_end{j}")]
                    )
                )
                < 1e-6
            )
        assert max(abs(np.max(peaks, axis=0) - [r.oil, r.hot])) < 1e-6
    return state


def main():
    path = OUT / "hourly.csv.gz"
    files = sorted(Path("checkpoints").glob("*.csv"))
    data = (
        pd.concat(map(pd.read_csv, files), ignore_index=True)
        if files
        else pd.read_csv(path)
    )
    groups = data.groupby(KEY)
    assert groups.ngroups == sum(map(len, SEEDS.values())) * (
        1 + len(EVENTS) * len(CONFIG)
    )
    rows = []
    for split, seeds in SEEDS.items():
        for seed in seeds:
            initial = inputs("hot", "none", seed=seed, hours=48)[4]
            warm = verify(
                groups.get_group((seed, "none", "warm")), seed, "none", "warm", initial
            )
            for event in EVENTS:
                for name in CONFIG:
                    f = groups.get_group((seed, event, name))
                    verify(f, seed, event, name, warm.copy())
                    dis = f.dis_b0 + f.dis_b1
                    rows.append(
                        dict(
                            split=split,
                            seed=seed,
                            event=event,
                            config=name,
                            ens=f.ens.sum(),
                            shortage_hours=(f.ens > 1e-6).sum(),
                            discharge=dis.sum(),
                            event_discharge=dis[f.h.between(28, 35)].sum(),
                            peak_hot=f.hot.max(),
                        )
                    )
    if files:
        data.to_csv(path, index=False, compression=dict(method="gzip", mtime=0))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "episodes.csv", index=False)
    effects = []
    for event, f in df[df.split == "holdout"].groupby("event"):
        wide = f.pivot(index="seed", columns="config", values="ens")
        for left, right in zip(list(CONFIG), list(CONFIG)[1:]):
            x = wide[left] - wide[right]
            half = t.ppf(0.975, len(x) - 1) * x.sem()
            effects.append(
                dict(
                    event=event,
                    base=left,
                    change=right,
                    n=len(x),
                    saved=x.mean(),
                    low=x.mean() - half,
                    high=x.mean() + half,
                    worse=(x < -1e-6).sum(),
                )
            )
    result = pd.DataFrame(effects)
    result.to_csv(OUT / "paired.csv", index=False)
    print(result.round(4).to_string(index=False))
    print(data.status.value_counts(), data[["hot", "oil", "vdiff", "balance"]].max())


if __name__ == "__main__":
    main()
