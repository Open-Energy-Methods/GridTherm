"""Audit saved trial grid and report annual paired differences by regime."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from gridtherm.thermal_gt226 import POLICIES, experiment_inputs
from gridtherm.cigre_reliability_refine import WARM, HOURS

OUT = Path(__file__).parent
REPS = range(44000, 44024)
REGIMES = ("sampled", "stress")


def delivery(lat, enabled):
    """Reconstruct arrivals and ages independently of controller."""
    last = np.array([-1, -1])
    accepted = np.zeros(lat.shape, bool)
    age = np.zeros(lat.shape)
    for i, rec in enumerate(lat):
        stamp = i - rec
        mask = (rec >= 0) & (stamp >= 0) & (stamp > last) & enabled
        accepted[i] = mask
        last = np.where(mask, stamp, last)
        age[i] = i - last
    return accepted[WARM:], age[WARM:]


def main():
    f = pd.read_csv(OUT / "annual.csv")
    keys = ["rep", "regime", "policy"]
    assert set(map(tuple, f[keys].values)) == {
        (r, g, p) for r in REPS for g in REGIMES for p in POLICIES
    }
    assert (
        not f.duplicated(keys).any()
        and np.isfinite(f.select_dtypes("number")).all().all()
    )
    assert (
        f.over.between(0, HOURS).all()
        and f.lole.between(0, HOURS).all()
        and f.eens.ge(0).all()
    )
    assert not f.ctrl_over.any()
    bound = f[f.policy.isin(["blind", "interval"])]
    assert not bound.over.any() and not bound.warm_over.any()
    assert bound[["pre_under", "post_under", "warm_under"]].max().max() < 1e-7
    assert (f.drop_updates == 0).all() and (f.max_age >= 48).all()
    for (rep, regime), g in f.groupby(["rep", "regime"]):
        lat = experiment_inputs(rep, regime, WARM + HOURS, WARM)[4]
        accepted, age = delivery(lat, True)
        rows = g[g.policy != "blind"]
        np.testing.assert_array_equal(rows.updates, np.full(len(rows), accepted.sum()))
        np.testing.assert_allclose(rows.age, age.mean(), rtol=0, atol=1e-9)
        assert np.all(rows.max_age == age.max())
        assert g[g.policy == "blind"].updates.item() == 0
    audit = pd.read_csv(OUT / "audit.csv")
    assert set(audit.policy) == {"point_0K", "interval"} and audit.hours.sum() == 18960
    assert (
        audit[["balance", "current_error", "state_error", "peak_error"]].max().max()
        < 1e-6
    )
    x = audit.merge(f, on=keys, validate="one_to_one")
    np.testing.assert_allclose(x.eens_x, x.eens_y, rtol=0, atol=1e-7)
    summary = (
        f.groupby(["regime", "policy"])
        .agg(
            eens=("eens", "mean"),
            lole=("lole", "mean"),
            cap=("cap", "mean"),
            discharge=("discharge", "mean"),
            hot=("hot", "max"),
            oil=("oil", "max"),
            over=("over", "sum"),
            affected=("over", lambda x: (x > 0).sum()),
            gap=("gap", "mean"),
            max_under=("pre_under", "max"),
            drop_over=("drop_over", "sum"),
            updates=("updates", "mean"),
            age=("age", "mean"),
            max_age=("max_age", "max"),
        )
        .reset_index()
    )
    effects = []
    for regime, g in f.groupby("regime"):
        for metric in [
            "eens",
            "lole",
            "cap",
            "charge",
            "discharge",
            "start_soc",
            "end_soc",
            "gap",
        ]:
            z = g.pivot(index="rep", columns="policy", values=metric)
            for name in POLICIES:
                if name == "blind":
                    continue
                delta = z[name] - z.blind
                half = t.ppf(0.975, len(delta) - 1) * delta.sem()
                effects.append(
                    dict(
                        regime=regime,
                        metric=metric,
                        policy=name,
                        n=len(delta),
                        difference=delta.mean(),
                        low=delta.mean() - half,
                        high=delta.mean() + half,
                    )
                )
    result = pd.DataFrame(effects)
    summary.to_csv(OUT / "summary.csv", index=False)
    result.to_csv(OUT / "paired.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(result[result.metric == "eens"].round(4).to_string(index=False))
    neg = pd.read_csv(OUT / "out_of_spec.csv")
    assert set(zip(neg.rep, neg.policy)) == {
        (r, p) for r in range(44000, 44008) for p in ["blind", "interval"]
    }
    assert len(neg) == 16 and np.isfinite(neg.select_dtypes("number")).all().all()
    print(
        neg.groupby("policy").agg(
            affected=("over", lambda z: (z > 0).sum()),
            hours=("over", "sum"),
            peak=("hot", "max"),
            under=("max_under", "max"),
        )
    )


if __name__ == "__main__":
    main()
