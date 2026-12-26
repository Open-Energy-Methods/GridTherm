"""Recompute paired results and check saved decisions with independent root/plant replay."""

import runpy
from pathlib import Path
import numpy as np
import pandas as pd
from gridtherm.cigre_mv import circuit, check
from gridtherm.thermal_gt226 import experiment_inputs
from gridtherm.cigre_gt227 import Rating
from gridtherm.cigre_reliability_refine import ETA
from run import case_inputs, JOBS, MODES

OUT = Path(__file__).parent
plant_replay = runpy.run_path(str(OUT.parent / "gt226" / "audit.py"))["plant_replay"]


def verify(f, kind, event, seed, mode):
    d, g, t, a, c, warm = case_inputs(kind, event, seed)
    assert (
        list(f.h) == list(range(len(a))) and (f.score.to_numpy() == (f.h >= warm)).all()
    )
    assert f.ens.min() >= -1e-7
    av = np.array([top.transformers for top in t])
    regime = "stress" if seed % 2 == 0 else "sampled"
    params, offset, *_ = experiment_inputs(seed, regime, len(a), warm)
    k = []
    for row, top in zip(f.itertuples(), t):
        s = np.array(
            [getattr(row, f"p{j+1}") + 1j * getattr(row, f"q{j+1}") for j in range(14)]
        )
        lim = circuit(top).limit.copy()
        lim[:4] = np.repeat([row.k0, row.k1], 2)
        r, bad = check(s, top, lim)
        if bad or r["balance"] > 1e-6:
            raise RuntimeError("AC replay failed")
        k.append(r["current"][:4].reshape(2, 2).max(1))
    k = np.array(k)
    np.testing.assert_allclose(k, f[["curr0", "curr1"]], rtol=0, atol=1e-7)
    state, peak = plant_replay(a, k, av, params, offset)
    np.testing.assert_allclose(peak, f[["oil", "hot"]], rtol=0, atol=1e-6)
    saved = np.stack(
        [f[["true_oil0", "true_grad0"]], f[["true_oil1", "true_grad1"]]], axis=1
    )
    np.testing.assert_allclose(state[1:], saved, rtol=0, atol=1e-6)
    assert np.array_equal(f.over, (peak[:, 0] > 95 + 1e-7) | (peak[:, 1] > 110 + 1e-7))
    assert np.array_equal(
        f.over_margin, (peak[:, 0] > 94 + 1e-7) | (peak[:, 1] > 109 + 1e-7)
    )
    np.testing.assert_allclose(
        np.diff(np.r_[0, f.soc]), ETA * f.charge - f.discharge / ETA, rtol=0, atol=1e-7
    )
    assert f.soc.between(-1e-7, 6 + 1e-7).all()
    if mode != "ranked":
        active = f[[f"p{i+1}" for i in range(14)]].sum(1)
        np.testing.assert_allclose(
            active,
            f.demand - f.ens - f.renew_used + f.charge - f.discharge,
            rtol=0,
            atol=1e-7,
        )
        for j in range(2):
            ch, ds, q, s = [f[f"{name}{j}"] for name in ("ch", "dis", "qbat", "soc")]
            assert (ch * ds < 1e-7).all()
            assert np.hypot(ch - ds, q).max() <= 1.2 + 1e-7
            assert s.between(-1e-7, 3 + 1e-7).all()
            np.testing.assert_allclose(
                np.diff(np.r_[0, s]), ETA * ch - ds / ETA, rtol=0, atol=1e-7
            )
        assert f.vdiff.max() < 1e-7 and f.balance.max() < 1e-6
    assert f.ctrl_hot.max() <= 109 + 1e-7 and f.ctrl_oil.max() <= 94 + 1e-7
    if mode != "fixed":
        assert (
            not f.over_margin.any()
            and f[["pre_under", "post_under"]].max().max() < 1e-7
        )
    scored = f[f.score]
    return dict(
        kind=kind,
        event=event,
        seed=seed,
        regime=regime,
        mode=mode,
        hours=len(scored),
        ens=scored.ens.sum(),
        all_ens=f.ens.sum(),
        lole=(scored.ens > 1e-6).sum(),
        hot=scored.hot.max(),
        oil=scored.oil.max(),
        over=scored.over.sum(),
        over_margin=scored.over_margin.sum(),
        start_soc=f.soc.iloc[warm - 1],
        end_soc=f.soc.iloc[-1],
        discharge=scored.discharge.sum(),
        shortened=(f.status == "shortened").sum(),
        seconds=f.seconds.sum(),
        pre_under=f.pre_under.max(),
        post_under=f.post_under.max(),
    )


def main():
    df = pd.read_csv(OUT / "episodes.csv.gz", dtype={"event": str})
    groups = df.groupby(["kind", "event", "seed", "mode"])
    expected = {
        (k, e, s, m)
        for k, e, s in JOBS
        for m in MODES + (["ranked"] if k != "hot" else [])
    }
    assert set(groups.groups) == expected
    result = pd.DataFrame([verify(group, k, e, s, m) for (k, e, s, m), group in groups])
    result.to_csv(OUT / "summary.csv", index=False)
    print(
        result.groupby(["kind", "regime", "mode"])
        .agg(
            n=("ens", "size"),
            mean_ens=("ens", "mean"),
            total_ens=("ens", "sum"),
            hot=("hot", "max"),
            over=("over", "sum"),
            over_margin=("over_margin", "sum"),
            start_soc=("start_soc", "mean"),
            end_soc=("end_soc", "mean"),
            shortened=("shortened", "sum"),
            seconds=("seconds", "sum"),
        )
        .round(4)
        .to_string()
    )
    pairs = []
    for kind, g in result.groupby("kind"):
        for (event, seed), x in g.groupby(["event", "seed"]):
            ref = x[x["mode"] == "blind"].iloc[0]
            for row in x.itertuples():
                if row.mode == "blind":
                    continue
                pairs.append(
                    dict(
                        kind=kind,
                        event=event,
                        seed=seed,
                        regime=row.regime,
                        comparison=row.mode,
                        ens_delta=row.ens - ref.ens,
                        all_ens_delta=row.all_ens - ref.all_ens,
                        start_soc_delta=row.start_soc - ref.start_soc,
                        end_soc_delta=row.end_soc - ref.end_soc,
                    )
                )
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)
    print(
        "PASS",
        len(result),
        "episodes",
        len(df),
        "complete independently reconstructed hours",
    )


if __name__ == "__main__":
    main()
