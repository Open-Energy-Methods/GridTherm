"""Fresh first-path audit using AC root solution and direct thermal reconstruction."""

from pathlib import Path
import numpy as np
import pandas as pd
from gridtherm.thermal_gt224 import dispatch, gains_for
from gridtherm.thermal_gt225 import dispatch as rate_dispatch


def replay(gains, a, av, k, policy):
    state = gains * np.array(
        [60 * ((1 + 8.67 * 0.55**2) / 9.67) ** 0.8, 1.1 * 16.4 * 0.55**1.6]
    )
    state[:, 0] += a[0]
    eq = np.stack(
        [
            a[:, None] + av * 60 * ((1 + 8.67 * k * k) / 9.67) ** 0.8 * gains[:, 0],
            av * 1.1 * 16.4 * k**1.6 * gains[:, 1],
        ],
        axis=2,
    )
    result = []
    minutes = np.arange(0, 61, 15)[:, None, None]
    for e in eq:
        tau = (
            np.where(e > state, [135.0, 6.0], [225.0, 10.0])
            if policy
            else np.array([180.0, 8.0])
        )
        tr = e + (state - e) * np.exp(-minutes / tau)
        result.append([tr[:, :, 0].max(), np.maximum(tr[1:], tr[:-1]).sum(2).max()])
        state = tr[-1]
    return np.array(result)


from gridtherm.cigre_reliability_refine import (
    trajectory,
    matrices,
    WARM,
    HOURS,
    simulate69,
    topology,
)
from gridtherm.cigre_mv import circuit, check


def audit(rep=43000):
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    result = []
    for draw in [0, 1]:
        gains = gains_for(rep, -2)
        full, s, loads = (rate_dispatch if draw else dispatch)(gains, *args)
        if draw == 0:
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
        peaks = replay(gains, a, m[-1][m[0]], actual, draw)
        np.testing.assert_allclose(peaks[:, :2], full[:, 1:3], rtol=0, atol=1e-6)
        result.append(
            dict(
                rep=rep,
                policy=draw,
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
