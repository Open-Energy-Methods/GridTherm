"""Numerical audit of one full path for interval and unguarded sensor dispatch.

Independent vectorized plant integration and extrema; AC root replay.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from gridtherm.thermal_gt226 import dispatch, experiment_inputs, POLICIES
from gridtherm.thermal_gt224 import gains_for
from gridtherm.cigre_reliability_refine import WARM, matrices, trajectory, topology
from gridtherm.cigre_mv import circuit, check


def plant_replay(a, k, av, params, offset):
    eq = np.stack(
        [
            a[:, None] + av * params[:, 0] * 60 * ((1 + 8.67 * k * k) / 9.67) ** 0.8,
            av * params[:, 1] * 1.1 * 16.4 * k**1.6,
        ],
        axis=2,
    )
    init = (
        params[:, :2]
        * [60 * ((1 + 8.67 * 0.55**2) / 9.67) ** 0.8, 1.1 * 16.4 * 0.55**1.6]
        + offset
    )
    init[:, 0] += a[0]
    decay = np.exp(-60 / params[:, 2:])
    states = np.empty((len(a) + 1, 2, 2))
    states[0] = init
    for j in range(2):
        for i, b in enumerate(decay[j]):
            states[1:, j, i] = lfilter(
                [1 - b], [1, -b], eq[:, j, i], zi=[init[j, i] * b]
            )[0]
    diff = states[:-1] - eq
    num = -diff[:, :, 1] * params[:, 2]
    den = diff[:, :, 0] * params[:, 3]
    ratio = np.divide(num, den, out=np.zeros_like(den), where=den != 0)
    t = np.clip(
        np.log(np.maximum(1e-100, ratio)) / (1 / params[:, 3] - 1 / params[:, 2]), 0, 60
    )
    inner = eq + diff * np.exp(-t[:, :, None] / params[:, 2:])
    hot = np.maximum.reduce(
        [x.sum(axis=2) for x in (states[:-1], states[1:], inner)]
    ).max(axis=1)
    oil = np.maximum(states[:-1, :, 0], states[1:, :, 0]).max(axis=1)
    return states, np.c_[oil, hot]


def run():
    rep = 44000
    regime = "stress"
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    av = m[-1][m[0]]
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    p, off, bias, noise, lat = experiment_inputs(rep, regime, len(a), WARM)
    result = []
    for name in ["point_0K", "interval"]:
        f, s, k, z, truth = dispatch(
            gains_for(rep, -2), p, off, bias, noise, lat, *POLICIES[name], *args
        )
        np.testing.assert_allclose(
            s.real.sum(1),
            d.real.sum(1) - f[:, 0] - f[:, 5] + f[:, 6] - f[:, 7],
            rtol=0,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            np.diff(np.r_[0, f[:, 8]]),
            0.95 * f[:, 6] - f[:, 7] / 0.95,
            rtol=0,
            atol=1e-7,
        )
        current = np.zeros_like(k)
        bal = 0.0
        for h, code in enumerate(codes):
            top = topology(int(code))
            lim = circuit(top).limit.copy()
            lim[:4] = np.repeat(f[h, 13:15], 2)
            v, bad = check(s[h], top, lim)
            assert not bad
            current[h] = v["current"][:4].reshape(2, 2).max(1)
            bal = max(bal, v["balance"])
        np.testing.assert_allclose(current, k, rtol=0, atol=1e-7)
        states, peak = plant_replay(a, current, av, p, off)
        np.testing.assert_allclose(states, truth, rtol=0, atol=1e-6)
        np.testing.assert_allclose(peak, z[:, :2], rtol=0, atol=1e-6)
        result.append(
            dict(
                rep=rep,
                regime=regime,
                policy=name,
                hours=len(a),
                balance=bal,
                current_error=abs(current - k).max(),
                state_error=abs(states - truth).max(),
                peak_error=abs(peak - z[:, :2]).max(),
                eens=f[WARM:, 0].sum(),
            )
        )
    return pd.DataFrame(result)


if __name__ == "__main__":
    data = run()
    data.to_csv(Path(__file__).with_name("audit.csv"), index=False)
    print(data)
