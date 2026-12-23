import numpy as np
import pytest
from gridtherm import thermal_gt224 as model
from gridtherm.cigre_reliability_refine import (
    trajectory,
    matrices,
    simulate69,
    cap,
    thermal,
)


def test_draws():
    a = model.gains_for(42, 0)
    assert np.array_equal(a, model.gains_for(42, 0))
    assert not np.array_equal(a, model.gains_for(43, 0))
    assert np.all((a >= [0.92, 0.9]) & (a <= [1.08, 1.10]))
    with pytest.raises(ValueError):
        model.gains_for(0, -3)


@pytest.mark.parametrize("on", [False, True])
def test_original(on):
    args = (65.0, 10.0, 1.15, 32.0, on)
    np.testing.assert_array_equal(model.thermal(*args, 1.08, 1.10), thermal(*args))
    assert model.cap(65.0, 10.0, 32.0, on, True, 1.08, 1.10) == cap(
        65.0, 10.0, 32.0, on, True
    )


def test_controller_matches():
    a, d, r, c, _, _ = trajectory(52, "shared_weather", 96, 24)
    args = (
        a,
        d,
        r,
        *matrices(c),
        True,
        True,
        np.array([4, 9]),
        24,
        0.0,
        0,
        0.0,
        True,
        True,
    )
    base, s = simulate69(*args)
    result, t, k = model.dispatch(model.gains_for(52, -2), *args)
    np.testing.assert_array_equal(base, result[24:])
    np.testing.assert_array_equal(s, t[24:])


def test_bounds():
    rng = np.random.default_rng(42)
    a = rng.uniform(-8, 35, 100)
    av = rng.random((100, 2)) > 0.2
    k = rng.uniform(0, 1.3, (100, 2)) * av
    upper = model.replay(model.gains_for(0, -2), a, av, k)
    for i in range(10):
        p = model.replay(model.gains_for(0, i), a, av, k)
        assert np.all(p <= upper + 1e-10)
        assert np.all(p[:, 1] >= p[:, 2] - 1e-10)


def test_cooling_after_outage():
    gains = model.gains_for(0, -1)
    oil, grad = model.initial(gains, 20.0)
    p = model.replay(gains, np.full(2, 20.0), np.zeros((2, 2), bool), np.zeros((2, 2)))
    assert p[1, 2] == pytest.approx(
        20 + (oil[0] - 20) * np.exp(-1 / 3) + grad[0] * np.exp(-7.5)
    )


def test_capacity_order():
    for o in [60.0, 80.0, 90.0]:
        vals = [
            model.cap(o, 12.0, 34.0, True, True, *g)
            for g in [(0.92, 0.9), (1.0, 1.0), (1.08, 1.1)]
        ]
        assert vals[0] >= vals[1] >= vals[2]
        for k, g in zip(vals, [(0.92, 0.9), (1.0, 1.0), (1.08, 1.1)]):
            _, _, oil, hot = model.thermal(o, 12.0, k, 34.0, True, *g)
            assert oil <= 95 and hot <= 110
