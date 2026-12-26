"""GT-226. Each path/regime uses identical true plant, initial state and telemetry."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gridtherm.thermal_gt226 import dispatch, experiment_inputs, POLICIES
from gridtherm.thermal_gt224 import gains_for
from gridtherm.cigre_reliability_refine import WARM, matrices, trajectory

OUT = Path(__file__).parent
REPS = range(44000, 44024)
REGIMES = ("sampled", "stress")


def case(rep):
    path = Path("cache226") / f"{rep}.csv"
    if path.exists():
        return pd.read_csv(path)
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    av = m[-1][m[0]]
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    rows = []
    for regime in REGIMES:
        sensor = experiment_inputs(rep, regime, len(a), WARM)
        for name, (mode, margin) in POLICIES.items():
            f, s, k, z, truth = dispatch(
                gains_for(rep, -2), *sensor, mode, margin, *args
            )
            if (
                not np.isfinite(f).all()
                or not np.isfinite(z).all()
                or not np.isfinite(truth).all()
                or f[:, 9].any()
                or f[:, 17].max() > 1.2 + 1e-7
            ):
                raise RuntimeError("invalid AC/SOC dispatch")
            if name in ("blind", "interval") and (
                z[:, [2, 10]].max() > 1e-7 or z[:, 5].any()
            ):
                raise RuntimeError("bound failed")
            ff = f[WARM:]
            zz = z[WARM:]
            rows.append(
                dict(
                    rep=rep,
                    regime=regime,
                    policy=name,
                    eens=ff[:, 0].sum(),
                    lole=(ff[:, 0] > 1e-6).sum(),
                    cap=ff[:, 13:15][av[WARM:]].mean(),
                    charge=ff[:, 6].sum(),
                    discharge=ff[:, 7].sum(),
                    start_soc=f[WARM - 1, 8],
                    end_soc=ff[-1, 8],
                    hot=zz[:, 1].max(),
                    oil=zz[:, 0].max(),
                    over=(zz[:, 5] > 0).sum(),
                    warm_over=(z[:WARM, 5] > 0).sum(),
                    controller_hot=ff[:, 2].max(),
                    controller_oil=ff[:, 1].max(),
                    ctrl_over=(zz[:, 4] > 0).sum(),
                    pre_under=zz[:, 10].max(),
                    post_under=zz[:, 2].max(),
                    warm_under=z[:WARM, 10].max(),
                    gap=(zz[:, 3]).mean(),
                    updates=zz[:, 6:8].sum(),
                    age=zz[:, 8:10].mean(),
                    max_age=zz[:, 8:10].max(),
                    drop_updates=zz[24 * 200 : 24 * 200 + 48, 6:8].sum(),
                    drop_over=(zz[24 * 200 : 24 * 200 + 48, 5] > 0).sum(),
                )
            )
    result = pd.DataFrame(rows)
    tmp = path.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(path)
    return result


if __name__ == "__main__":
    Path("cache226").mkdir(exist_ok=True)
    case(REPS.start)
    with ProcessPoolExecutor(7) as pool:
        result = pd.concat(pool.map(case, REPS), ignore_index=True)
    result.to_csv(OUT / "annual.csv", index=False)
