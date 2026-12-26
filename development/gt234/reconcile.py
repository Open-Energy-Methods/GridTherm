"""Reconcile local hourly exports with archived scored results."""
from pathlib import Path
import numpy as np
import pandas as pd


def audit():
    rows = pd.read_csv(Path(__file__).with_name("campaign.csv"))
    assert len(rows) == 48
    for r in rows.itertuples():
        path = Path("cache233") / str(r.seed) / f"{r.mode}-{r.latency}.csv.gz"
        f = pd.read_csv(path, float_precision="round_trip")
        assert np.array_equal(f.h, np.arange(9480))
        assert np.array_equal(f.score, f.h >= 720)
        assert f["mode"].eq(r.mode).all()
        assert not f.over.any() and not f.over_margin.any()
        s = f.loc[f.score]
        assert s.ens.notna().all()
        np.testing.assert_allclose([s.ens.sum(), s.ens.max(), s.hot.max(), s.oil.max(),
                                    f.soc.iloc[-1], f.ens.sum()],
                                   [r.ens, r.peak, r.hot, r.oil, r.end_soc, r.all_ens],
                                   atol=1e-8, rtol=0)
        assert [(s.ens > x).sum() for x in (1e-6, .01, .1, 1)] == [
            r.lole, r.above_001, r.above_01, r.above_1]
    print("48 annual traces reconciled")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    audit()
