"""Fresh first-path audit using AC root solution and direct thermal reconstruction."""

from pathlib import Path
import numpy as np
import pandas as pd
from gridtherm.thermal_gt224 import dispatch, replay, gains_for
from gridtherm.cigre_reliability_refine import (
    trajectory,
    matrices,
    WARM,
    HOURS,
    simulate69,
    topology,
)
from gridtherm.cigre_mv import circuit, check


def audit(rep=42000):
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    result = []
    for draw in [-2, -1, 0]:
        gains = gains_for(rep, draw)
        full, s, loads = dispatch(gains, *args)
        if draw == -2:
            old, inj = simulate69(*args)
            np.testing.assert_array_equal(old, full[WARM:])
            np.testing.assert_array_equal(inj, s[WARM:])
        np.testing.assert_allclose(
            s.real.sum(1),
            d.real.sum(1) - full[:, 0] - full[:, 5] + full[:, 6] - full[:, 7],
            rtol=0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.diff(np.r_[0, full[:, 8]]),
            0.95 * full[:, 6] - full[:, 7] / 0.95,
            rtol=0,
            atol=1e-8,
        )
        actual = np.zeros_like(loads)
        balance = 0.0
        for h, code in enumerate(codes):
            top = topology(int(code))
            lim = circuit(top).limit.copy()
            lim[:4] = np.repeat(full[h, 13:15], 2)
            v, bad = check(s[h], top, lim)
            if bad or v["balance"] > 1e-6:
                raise RuntimeError("AC replay failed")
            actual[h] = v["current"][:4].reshape(2, 2).max(1)
            balance = max(balance, v["balance"])
        np.testing.assert_allclose(actual, loads, rtol=0, atol=1e-7)
        peaks = replay(gains, a, m[-1][m[0]], actual)
        np.testing.assert_allclose(peaks[:, :2], full[:, 1:3], rtol=0, atol=1e-6)
        result.append(
            dict(
                rep=rep,
                draw=draw,
                hours=len(a),
                balance=balance,
                current_error=abs(actual - loads).max(),
                thermal_error=abs(peaks[:, :2] - full[:, 1:3]).max(),
                eens=full[WARM:, 0].sum(),
            )
        )
    return pd.DataFrame(result)


if __name__ == "__main__":
    data = audit()
    data.to_csv(Path(__file__).with_name("audit.csv"), index=False)
    print(data)
