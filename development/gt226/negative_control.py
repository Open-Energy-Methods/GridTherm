"""Out-of-specification sensor bias challenge. Deliberately violates observer premise."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import numpy as np
from gridtherm.thermal_gt226 import dispatch, experiment_inputs, POLICIES
from gridtherm.thermal_gt224 import gains_for
from gridtherm.cigre_reliability_refine import WARM, matrices, trajectory


def case(rep):
    a, d, r, c, _, _ = trajectory(rep, "shared_weather")
    m = matrices(c)
    params, offset, bias, noise, lat = experiment_inputs(rep, "stress", len(a), WARM)
    bias[:] = -3.25
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    result = []
    for name in ["blind", "interval"]:
        f, _, _, z, _ = dispatch(
            gains_for(rep, -2), params, offset, bias, noise, lat, *POLICIES[name], *args
        )
        if f[:, 9].any() or not np.isfinite(z).all():
            raise RuntimeError("invalid numerical run")
        v = z[WARM:]
        result.append(
            dict(
                rep=rep,
                policy=name,
                eens=f[WARM:, 0].sum(),
                hot=v[:, 1].max(),
                oil=v[:, 0].max(),
                over=(v[:, 5] > 0).sum(),
                max_under=v[:, 10].max(),
                post_under=v[:, 2].max(),
            )
        )
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        out = pd.DataFrame(
            [r for rows in pool.map(case, range(44000, 44008)) for r in rows]
        )
    out.to_csv(Path(__file__).with_name("out_of_spec.csv"), index=False)
    print(
        out.groupby("policy")[["over", "hot", "max_under", "post_under"]].agg(
            ["sum", "max"]
        )
    )
