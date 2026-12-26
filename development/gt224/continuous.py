"""Audit continuous-time maxima inside constant-input hours, including stationary points."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from gridtherm.thermal_gt224 import gains_for, dispatch
from gridtherm.cigre_reliability_refine import WARM, matrices, trajectory


def extrema(a, k, on, gains):
    """Oil and gradient are sums of a steady term and a decaying transient."""
    tau = np.array([180.0, 8.0])
    rise = 60 * ((1 + 8.67 * k * k) / 9.67) ** 0.8
    grad = 1.1 * 16.4 * k**1.6
    eq = np.stack(
        [a[:, None] + on * rise * gains[:, 0], on * grad * gains[:, 1]], axis=2
    )
    init = gains * [60 * ((1 + 8.67 * 0.55**2) / 9.67) ** 0.8, 1.1 * 16.4 * 0.55**1.6]
    init[:, 0] += a[0]
    decay = np.exp(-60 / tau)
    start = np.empty_like(eq)
    start[0] = init
    for j in range(2):
        for i, b in enumerate(decay):
            start[1:, j, i] = lfilter(
                [1 - b], [1, -b], eq[:-1, j, i], zi=[init[j, i] * b]
            )[0]
    diff = start - eq
    # h'(t)=0 when exp(t*(1/tau_g-1/tau_o))=-G*tau_o/(O*tau_g)
    den = diff[:, :, 0] * tau[1]
    ratio = np.divide(
        -diff[:, :, 1] * tau[0], den, out=np.zeros_like(den), where=den != 0
    )
    t = np.clip(np.log(np.maximum(1e-100, ratio)) / (1 / tau[1] - 1 / tau[0]), 0, 60)
    end = eq + decay * diff
    inner = eq + diff * np.exp(-t[:, :, None] / tau)
    hot = np.maximum.reduce([x.sum(axis=2) for x in (start, inner, end)])
    oil = np.maximum(start[:, :, 0], end[:, :, 0])
    return np.column_stack((oil.max(axis=1), hot.max(axis=1)))


def task(rep):
    a, d, r, codes, _, _ = trajectory(rep, "shared_weather")
    m = matrices(codes)
    av = m[-1][m[0]]
    args = (a, d, r, *m, True, True, np.array([4, 9]), WARM, 0.0, 0, 0.0, True, True)
    result = []
    for policy in [-2, -1]:
        out, _, k = dispatch(gains_for(rep, policy), *args)
        for draw in range(8):
            oil, hot = extrema(a, k, av, gains_for(rep, draw))[WARM:].T
            over = (oil > 95 + 1e-7) | (hot > 110 + 1e-7)
            result.append(
                dict(
                    rep=rep,
                    draw=draw,
                    policy=policy,
                    over_hours=over.sum(),
                    peak_oil=oil.max(),
                    peak_hot=hot.max(),
                    oil_hours=(oil > 95 + 1e-7).sum(),
                    hot_hours=(hot > 110 + 1e-7).sum(),
                    eens=out[WARM:, 0].sum(),
                )
            )
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        frame = pd.DataFrame(
            [row for rows in pool.map(task, range(42000, 42016)) for row in rows]
        )
    frame.to_csv(Path(__file__).with_name("continuous.csv"), index=False)
    print(frame.groupby("policy").over_hours.describe())
