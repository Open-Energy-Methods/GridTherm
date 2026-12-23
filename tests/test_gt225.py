import numpy as np
import pytest
from gridtherm.thermal_gt225 import scenarios, physical, initial, thermal, cap
from gridtherm.thermal_gt224 import replay


def test_dependence():
    samples = list(scenarios(43001))
    assert len(samples) == 53
    x, y, z = [
        np.stack([p for name, _, p in samples if name == group])
        for group in ("independent", "high_fast", "high_slow")
    ]
    for q in (y, z):
        np.testing.assert_array_equal(np.sort(q, axis=0), np.sort(x, axis=0))
    for j in range(2):
        for q, sign in [(y, -1), (z, 1)]:
            s = q[np.argsort(q[:, j, 0]), j, :]
            assert np.all(np.diff(s[:, 1]) > 0)
            assert np.all(np.diff(s[:, 2:], axis=0) * sign > 0)


@pytest.mark.parametrize("which", [0, 1, 2, 3, 4, 8])
def test_continuous_maximum(which):
    p = list(scenarios(71))[which][2]
    rng = np.random.default_rng(140)
    a = rng.uniform(-15, 36, 32)
    k = rng.uniform(0.1, 1.3, (32, 2))
    av = rng.random(k.shape) > 0.2
    z = physical(a, k, av, p, 0, 1)
    assert z[:, 4].max() < 1e-8
    oil, g = initial(p, a[0])
    t = np.linspace(0, 60, 3601)[:, None]
    for h in range(len(a)):
        eo = a[h] + av[h] * p[:, 0] * 60 * ((1 + 8.67 * k[h] ** 2) / 9.67) ** 0.8
        eg = av[h] * p[:, 1] * 1.1 * 16.4 * k[h] ** 1.6
        o = eo + (oil - eo) * np.exp(-t / p[:, 2])
        y = eg + (g - eg) * np.exp(-t / p[:, 3])
        np.testing.assert_allclose(
            z[h, :2], [o.max(), (o + y).max()], atol=2e-5, rtol=0
        )
        oil, g = o[-1], y[-1]
    if which == 0:
        ref = replay(p, a, av, k)
        assert np.all(z[:, 1] <= ref[:, 1] + 1e-7)
        assert np.all(z[:, 1] >= ref[:, 2] - 1e-7)


def test_cooling_error():
    p = list(scenarios(0))[2][2]
    a = np.full(2, 20.0)
    k = np.zeros((2, 2))
    av = np.zeros_like(k, dtype=bool)
    assert physical(a, k, av, p, 0, 0)[0, 3] > 0
    assert physical(a, k, av, p, 0, 1)[0, 3] < 1e-8


def test_rate_cap():
    for o in (40.0, 60.0, 80.0, 90.0):
        k = cap(o, 15.0, 35.0, True, True, 1.08, 1.1)
        _, _, oil, hot = thermal(o, 15.0, k, 35.0, True, 1.08, 1.1)
        assert oil <= 95 and hot <= 110
    assert cap(70.0, 12.0, 32.0, False, True, 1.08, 1.10) == 0


def test_invalid_rates():
    p = np.ones((2, 4))
    with pytest.raises(ValueError):
        physical(np.zeros(2), np.zeros((2, 2)), np.ones((2, 2), bool), p, 0, 1)
