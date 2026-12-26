"""Audit saved evidence and use weather/outage paths as independent units."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from gridtherm.thermal_gt225 import scenarios

OUT = Path(__file__).parent


def main():
    f = pd.read_csv(OUT / "replays.csv")
    audit = pd.read_csv(OUT / "audit.csv")
    assert set(f.rep) == set(range(43000, 43032)) and len(f) == 3392
    assert np.isfinite(f.select_dtypes("number")).all().all()
    assert not f.duplicated(["rep", "policy", "mode", "draw"]).any()
    assert (f.over >= f.hot_hours).all() and (f.over >= f.oil_hours).all()
    assert (f.over <= f.oil_hours + f.hot_hours).all()
    assert not f.loc[(f.policy == 1) | (f["mode"] == "reference"), "over"].any()
    assert f.loc[f.policy == 1, "component_under"].max() < 1e-7
    assert f.controller_hot.max() <= 110 + 1e-7 and f.controller_oil.max() <= 95 + 1e-7
    metrics = [
        "eens",
        "lole",
        "cap",
        "charge",
        "discharge",
        "start_soc",
        "end_soc",
        "controller_hot",
        "controller_oil",
    ]
    assert f.groupby(["rep", "policy"])[metrics].nunique().max().max() == 1
    cols = [
        "oil_gain1",
        "grad_gain1",
        "tau_o1",
        "tau_g1",
        "oil_gain2",
        "grad_gain2",
        "tau_o2",
        "tau_g2",
    ]
    for rep, frame in f.groupby("rep"):
        truth = {(m, i): p.ravel() for m, i, p in scenarios(rep)}
        for policy in [0, 1]:
            z = frame[frame.policy == policy].set_index(["mode", "draw"])
            assert set(z.index) == set(truth)
            np.testing.assert_allclose(
                z[cols], np.stack([truth[i] for i in z.index]), atol=1e-12, rtol=0
            )
    annual = f[f["mode"] == "reference"][["rep", "policy", *metrics]]
    annual.to_csv(OUT / "annual.csv", index=False)
    assert (
        len(audit) == 2 and set(audit.policy) == {0, 1} and audit.hours.sum() == 18960
    )
    for row in audit.itertuples():
        assert (
            abs(
                annual[
                    (annual.rep == row.rep) & (annual.policy == row.policy)
                ].eens.item()
                - row.eens
            )
            < 1e-7
        )
    effects = []
    for metric in metrics:
        z = annual.pivot(index="rep", columns="policy", values=metric)
        x = z[1] - z[0]
        half = t.ppf(0.975, 31) * x.sem()
        effects.append(
            dict(
                metric=metric,
                fixed=z[0].mean(),
                rate_bound=z[1].mean(),
                difference=x.mean(),
                low=x.mean() - half,
                high=x.mean() + half,
            )
        )
    result = pd.DataFrame(effects)
    result.to_csv(OUT / "paired.csv", index=False)
    print(result.round(5).to_string(index=False))
    stress = []
    for (policy, mode), block in f.groupby(["policy", "mode"]):
        by = block.groupby("rep").over
        stress.append(
            dict(
                policy=policy,
                mode=mode,
                n=len(block),
                affected=(block.over > 0).sum(),
                paths=(by.max() > 0).sum(),
                hours=block.over.sum(),
                hot_hours=block.hot_hours.sum(),
                oil_hours=block.oil_hours.sum(),
                peak_hot=block.hot.max(),
                peak_oil=block.oil.max(),
                max_under=block.max_under.max(),
                cooling_under=block.cooling_under.max(),
            )
        )
    summary = pd.DataFrame(stress)
    summary.to_csv(OUT / "stress.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
