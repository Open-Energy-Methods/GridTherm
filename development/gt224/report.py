"""One independent cluster per weather/outage year. Equal draws per cluster."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from gridtherm.thermal_gt224 import gains_for


def summarize(frame):
    ids = range(42000, 42016)
    expected = {(i, d) for i in ids for d in range(-2, 8)}
    if len(frame) != len(expected) or set(zip(frame.rep, frame.draw)) != expected:
        raise ValueError("incomplete or duplicate cells")
    for row in frame.itertuples():
        np.testing.assert_allclose(
            [row.oil1, row.grad1, row.oil2, row.grad2],
            gains_for(row.rep, row.draw).ravel(),
            rtol=0,
            atol=1e-14,
        )
    draws = frame[frame.draw >= 0].copy()
    assert (
        np.isfinite(draws.values).all()
        and np.isfinite(
            frame.iloc[:, : frame.columns.get_loc("violations") + 1].values
        ).all()
    )
    assert not frame.violations.any() and frame.thermal_error.max() < 1e-7
    assert frame.peak_hot.max() <= 110 + 1e-7 and frame.peak_oil.max() <= 95 + 1e-7
    assert (draws.nominal_endpoint_hours <= draws.nominal_bound_hours).all()
    assert (
        not draws.envelope_bound_hours.any() and not draws.envelope_endpoint_hours.any()
    )
    base = frame[frame.draw == -1].set_index("rep")
    upper = frame[frame.draw == -2].set_index("rep")
    known = draws.groupby("rep").mean()
    results = []
    components = []

    def add(key, metric, v):
        assert len(v) == 16 and np.isfinite(v).all()
        half = t.ppf(0.975, 15) * v.sem()
        results.append(
            dict(
                comparison=key,
                metric=metric,
                mean=v.mean(),
                se=v.sem(),
                low=v.mean() - half,
                high=v.mean() + half,
            )
        )

    for k in [
        "eens",
        "lole",
        "mean_cap",
        "charge",
        "discharge",
        "start_soc",
        "end_soc",
    ]:
        for name, f in [
            ("nominal", base),
            ("envelope", upper),
            ("known", known),
            ("envelope_minus_known", upper - known),
            ("envelope_minus_nominal", upper - base),
        ]:
            add(name, k, f[k])
        within = draws.groupby("rep")[k].var().mean()
        between = known[k].var() - within / 8
        components.append(
            dict(
                metric=k,
                within_variance=within,
                between_variance=between,
                within_share=(
                    within / (within + between)
                    if between >= 0 and within + between > 1e-20
                    else np.nan
                ),
            )
        )
    for k in ["nominal_endpoint_hours", "nominal_bound_hours", "envelope_bound_hours"]:
        add("fixed_replay", k, known[k])
    draws["exceed"] = draws.nominal_endpoint_hours > 0
    add("fixed_replay", "any_endpoint_fraction", draws.groupby("rep").exceed.mean())
    return pd.DataFrame(results), pd.DataFrame(components)


if __name__ == "__main__":
    out = Path(__file__).parent
    f = pd.read_csv(out / "annual.csv")
    audit = pd.read_csv(out / "audit.csv")
    assert set(audit.draw) == {-2, -1, 0} and (audit.hours == 9480).all()
    for rec in audit.itertuples():
        assert (
            abs(f[(f.rep == rec.rep) & (f.draw == rec.draw)].eens.item() - rec.eens)
            < 1e-7
        )
    results, components = summarize(f)
    results.to_csv(out / "summary.csv", index=False)
    components.to_csv(out / "variance.csv", index=False)
    print(results.round(5).to_string(index=False))
    print(components)
    print(f[["nominal_endpoint_hot", "nominal_peak_oil", "thermal_error"]].max())
    paths = pd.read_csv(out / "continuous.csv")
    assert len(paths) == 256 and not paths.duplicated(["rep", "draw", "policy"]).any()
    assert np.isfinite(paths.values).all()
    for policy, name in [(-1, "nominal"), (-2, "envelope")]:
        stress = paths[paths.policy == policy]
        pairs = stress.merge(f[f.draw >= 0], on=["rep", "draw"], validate="one_to_one")
        assert len(pairs) == 128
        assert (pairs.over_hours >= pairs[name + "_endpoint_hours"]).all()
        assert (pairs.over_hours <= pairs[name + "_bound_hours"]).all()
        assert (pairs.peak_hot_x >= pairs[name + "_endpoint_hot"] - 1e-8).all()
        np.testing.assert_allclose(
            pairs.peak_oil_x, pairs[name + "_peak_oil"], rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            stress.eens,
            stress.rep.map(f[f.draw == policy].set_index("rep").eens),
            rtol=0,
            atol=1e-7,
        )
        print(
            name,
            stress.over_hours.sum(),
            (stress.over_hours > 0).sum(),
            stress[stress.over_hours > 0].rep.nunique(),
            stress.peak_hot.max(),
            stress.peak_oil.max(),
            stress.oil_hours.sum(),
            stress.hot_hours.sum(),
        )
