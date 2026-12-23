from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gridtherm import thermal_gt224 as base, thermal_gt225 as robust
from gridtherm.cigre_reliability_refine import WARM, matrices, trajectory

OUT = Path(__file__).parent
REPS = range(43000, 43032)


def inputs(rep):
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    return (
        codes,
        m[-1][m[0]],
        (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True),
    )


def year(rep):
    path = Path("cache225") / f"{rep}.csv"
    if path.exists():
        return pd.read_csv(path)
    codes, av, args = inputs(rep)
    rows = []
    for policy, model in enumerate([base, robust]):
        full, s, k = model.dispatch(base.gains_for(rep, -2), *args)
        if (
            not np.isfinite(full).all()
            or full[:, 9].any()
            or full[:, 17].max() > 1.2 + 1e-7
        ):
            raise RuntimeError("invalid dispatch")
        f = full[WARM:]
        metrics = dict(
            eens=f[:, 0].sum(),
            lole=(f[:, 0] > 1e-6).sum(),
            cap=f[:, 13:15][av[WARM:]].mean(),
            charge=f[:, 6].sum(),
            discharge=f[:, 7].sum(),
            start_soc=full[WARM - 1, 8],
            end_soc=f[-1, 8],
            controller_hot=f[:, 2].max(),
            controller_oil=f[:, 1].max(),
        )
        for mode, draw, p in robust.scenarios(rep):
            z = robust.physical(args[0], k, av, p, WARM, policy)
            oil = z[:, 0] > 95 + 1e-7
            hot = z[:, 1] > 110 + 1e-7
            if not np.isfinite(z).all() or (
                policy and (oil.any() or hot.any() or z[:, 4].max() > 1e-7)
            ):
                raise RuntimeError("envelope failed")
            rows.append(
                dict(
                    rep=rep,
                    policy=policy,
                    mode=mode,
                    draw=draw,
                    **metrics,
                    oil=z[:, 0].max(),
                    hot=z[:, 1].max(),
                    over=int((oil | hot).sum()),
                    oil_hours=oil.sum(),
                    hot_hours=hot.sum(),
                    max_under=max(0.0, z[:, 2].max()),
                    cooling_under=z[:, 3].max(),
                    under_hours=(z[:, 2] > 1e-7).sum(),
                    component_under=z[:, 4].max(),
                    **{
                        f"{name}{j+1}": p[j, i]
                        for i, name in enumerate(
                            ("oil_gain", "grad_gain", "tau_o", "tau_g")
                        )
                        for j in range(2)
                    },
                )
            )
    df = pd.DataFrame(rows)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return df


if __name__ == "__main__":
    Path("cache225").mkdir(exist_ok=True)
    year(REPS.start)
    with ProcessPoolExecutor(7) as pool:
        x = pd.concat(pool.map(year, REPS), ignore_index=True)
    x.to_csv(OUT / "replays.csv", index=False)
