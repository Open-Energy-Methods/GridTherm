from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gridtherm.thermal_gt224 import dispatch, replay, gains_for
from gridtherm.cigre_reliability_refine import (
    trajectory,
    matrices,
    WARM,
    HOURS,
    simulate69,
)

OUT = Path(__file__).parent
REPS = range(42000, 42016)
DRAWS = 8


def year(rep):
    path = Path("cache224") / f"{rep}.csv"
    if path.exists():
        return pd.read_csv(path)
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    av = m[-1][m[0]]
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    rows = []
    frozen = {}
    for draw in range(-2, DRAWS):
        gains = gains_for(rep, draw)
        full, s, loads = dispatch(gains, *args)
        if draw < 0:
            frozen[draw] = loads
        if draw == -2 and rep == REPS.start:
            old, inj = simulate69(*args)
            np.testing.assert_array_equal(old, full[WARM:])
            np.testing.assert_array_equal(inj, s[WARM:])
        if (
            not np.isfinite(full).all()
            or full[:, 9].any()
            or full[:, 17].max() > 1.2 + 1e-7
        ):
            raise RuntimeError("invalid dispatch")
        peaks = replay(gains, a, av, loads)
        err = np.abs(peaks[:, :2] - full[:, 1:3]).max()
        if err > 1e-7:
            raise RuntimeError("thermal replay mismatch")
        f = full[WARM:]
        row = dict(
            rep=rep,
            draw=draw,
            oil1=gains[0, 0],
            grad1=gains[0, 1],
            oil2=gains[1, 0],
            grad2=gains[1, 1],
            eens=f[:, 0].sum(),
            lole=(f[:, 0] > 1e-6).sum(),
            charge=f[:, 6].sum(),
            discharge=f[:, 7].sum(),
            start_soc=full[WARM - 1, 8],
            end_soc=f[-1, 8],
            peak_oil=f[:, 1].max(),
            peak_hot=f[:, 2].max(),
            mean_cap=f[:, 13:15][av[WARM:].astype(bool)].mean(),
            thermal_error=err,
            violations=int(full[:, 9].sum()),
        )
        if draw >= 0:
            for k, name in [(-1, "nominal"), (-2, "envelope")]:
                p = replay(gains, a, av, frozen[k])[WARM:]
                row[name + "_bound_hours"] = int(
                    ((p[:, 0] > 95 + 1e-7) | (p[:, 1] > 110 + 1e-7)).sum()
                )
                row[name + "_endpoint_hours"] = int(
                    ((p[:, 0] > 95 + 1e-7) | (p[:, 2] > 110 + 1e-7)).sum()
                )
                row[name + "_endpoint_hot"] = p[:, 2].max()
                row[name + "_peak_oil"] = p[:, 0].max()
            if row["envelope_bound_hours"]:
                raise RuntimeError("upper envelope failed")
        rows.append(row)
    result = pd.DataFrame(rows)
    tmp = path.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    tmp.replace(path)
    return result


if __name__ == "__main__":
    Path("cache224").mkdir(exist_ok=True)
    year(REPS.start)
    with ProcessPoolExecutor(7) as pool:
        frame = pd.concat(pool.map(year, REPS), ignore_index=True)
    frame.to_csv(OUT / "annual.csv", index=False)
