"""Recalculate the estimates from production rows without using stratified()."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from gridtherm.cigre_chronological_is import path_model, backward, HOURS, WARM


def verify(data, stats):
    P, event, pi = path_model()
    p = pi @ backward(P, event, HOURS, WARM, 24)[0, 24]
    assert data.rep.is_unique and len(data) == 256 and data.threshold.eq(24).all()
    assert np.isfinite(data.to_numpy()).all()
    assert (
        data.violations.eq(0).all()
        and data.peak_hot.max() <= 110 + 1e-7
        and data.peak_oil.max() <= 95 + 1e-7
    )
    assert (data.eens >= 0).all() and data.lole.between(0, HOURS).all()
    np.testing.assert_allclose(data.p, p, rtol=1e-12)
    for group, ids, w in [
        (1, range(20000, 20008), p),
        (0, range(20008, 20128), 1 - p),
        (-1, range(30000, 30128), 1),
    ]:
        block = data[data.stratum == group]
        assert set(block.rep) == set(ids)
        if group >= 0:
            assert ((block.both_down >= 24) == bool(group)).all()
        np.testing.assert_allclose(block.weight, w, atol=1e-9)
        np.testing.assert_allclose(block.log_lr, np.log(w), atol=1e-9)
    assert set(stats.metric) == {"eens", "lole", "both_down"} and len(stats) == 3
    for r in stats.itertuples():
        x, y, z = [data.loc[data.stratum == i, r.metric].values for i in [0, 1, -1]]
        u, v = (1 - p) * x, p * y
        a, b = [w.var(ddof=1) / len(w) for w in [u, v]]
        df = (a + b) ** 2 / (a * a / 119 + b * b / 7)
        se = np.sqrt(a + b)
        mu = u.mean() + v.mean()
        half = t.ppf(0.975, df) * se
        var = z.var(ddof=1) / 128
        np.testing.assert_allclose(
            [
                r.estimate,
                r.se,
                r.low,
                r.high,
                r.ordinary,
                r.ordinary_se,
                r.severe_contribution,
                r.variance_ratio,
            ],
            [
                mu,
                se,
                mu - half,
                mu + half,
                z.mean(),
                np.sqrt(var),
                v.mean(),
                (a + b) / var,
            ],
            rtol=1e-9,
        )
    print("PASS 256 annual records and 3 weighted estimates")


if __name__ == "__main__":
    out = Path(__file__).parent
    verify(pd.read_csv(out / "annual.csv"), pd.read_csv(out / "stats.csv"))
