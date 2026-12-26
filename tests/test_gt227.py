import numpy as np
import pytest
from gridtherm.cigre_gt227 import (
    decide,
    causal_forecast,
    update_upper,
    upper_initial,
    Rating,
    inputs,
    replay_mpc,
)
from gridtherm.thermal_gt226 import experiment_inputs
from gridtherm.thermal_gt225 import thermal


def data(n=12):
    return inputs("hot", "none", hours=n)[:4]


def test_forecast_prefix():
    d, g, t, a = data(32)
    x = causal_forecast(d, g, t, a, 26, 3)
    d[27:] *= 20
    g[27:] = 0
    a[27:] += 500
    t[27:] = [t[0]] * 5
    y = causal_forecast(d, g, t, a, 26, 3)
    for i in [0, 1, 3]:
        np.testing.assert_array_equal(x[i], y[i])
    assert x[2] == y[2]


def test_plan_bound():
    d, g, t, a = data()
    for robust in [False, True]:
        p, cert, status = decide(
            d[:3],
            g[:3],
            t[:3],
            a[:3],
            upper_initial(a[0]),
            np.zeros(2),
            0,
            Rating(),
            robust,
        )
        for i, (_, o, h, s) in enumerate(cert):
            assert h <= 109 and o <= 94
            assert np.all(s[:, 0] <= p["oil_bound"][4 * (i + 1)] + 1e-6)
            assert np.all(s[:, 1] <= p["grad_bound"][4 * (i + 1)] + 1e-6)


def test_update_causal_stale():
    state = np.array([[80.0, 15.0], [80.0, 15.0]])
    history = [(30.0, (True, True), np.array([0.8, 0.8]))]
    x, last = update_upper(
        state, history, np.array([[60.0, 8.0], [61.0, 9.0]]), [0, 0], np.full(2, -1), 1
    )
    np.testing.assert_allclose(
        x[0], thermal(62.0, 10.0, 0.8, 30.0, True, 1.08, 1.10)[:2]
    )
    np.testing.assert_array_equal(
        update_upper(x, history, np.zeros((2, 2)), [0, 0], last, 1)[0], x
    )
    with pytest.raises(ValueError):
        update_upper(state, history, np.ones((2, 2)), [2, 0], last, 1)


def test_observed_run():
    d, g, t, a = data(6)
    sensor = experiment_inputs(45500, "stress", len(a), 0)
    rows = replay_mpc(d, g, t, a, sensor, "observed", warm=0)
    assert max(r["post_under"] for r in rows) < 1e-7
    assert max(r["hot"] for r in rows) < 109
    assert max(r["vdiff"] for r in rows) < 1e-7
    soc = np.array([r["soc"] for r in rows])
    np.testing.assert_allclose(
        np.diff(np.r_[0, soc]),
        [0.95 * r["charge"] - r["discharge"] / 0.95 for r in rows],
        atol=1e-7,
    )


def test_refinement_and_export():
    d, g, t, a = data(4)
    sensor = experiment_inputs(45500, "stress", len(a), 0)
    rows = replay_mpc(d, g, t, a, sensor, "refined", warm=0)
    for r in rows:
        assert np.hypot(r["ch0"] - r["dis0"], r["qbat0"]) <= 1.2 + 1e-7
        assert np.hypot(r["ch1"] - r["dis1"], r["qbat1"]) <= 1.2 + 1e-7
        assert (
            abs(
                sum(r[f"p{i+1}"] for i in range(14))
                - r["demand"]
                + r["ens"]
                + r["renew_used"]
                - r["charge"]
                + r["discharge"]
            )
            < 1e-7
        )
