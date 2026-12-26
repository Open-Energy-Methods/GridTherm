from pathlib import Path
import runpy
import numpy as np
from gridtherm.thermal_gt224 import gains_for, initial, replay

extrema = runpy.run_path(
    str(Path(__file__).parents[1] / "development/gt224/continuous.py")
)["extrema"]


def test_extrema():
    rng = np.random.default_rng(12)
    gains = gains_for(0, 0)
    a = rng.uniform(-15, 37, 96)
    k = rng.uniform(0, 1.3, (96, 2))
    av = rng.random(k.shape) > 0.13
    peaks = extrema(a, k, av, gains)
    bounds = replay(gains, a, av, k)
    np.testing.assert_allclose(peaks[:, 0], bounds[:, 0], atol=1e-10)
    assert (peaks[:, 1] <= bounds[:, 1] + 1e-9).all()
    assert (peaks[:, 1] >= bounds[:, 2] - 1e-9).all()
    o, g = initial(gains, a[0])
    minutes = np.linspace(0, 60, 3601)[:, None]
    for h in range(len(a)):
        oe = a[h] + av[h] * gains[:, 0] * 60 * ((1 + 8.67 * k[h] ** 2) / 9.67) ** 0.8
        ge = av[h] * gains[:, 1] * 1.1 * 16.4 * k[h] ** 1.6
        oil = oe + (o - oe) * np.exp(-minutes / 180)
        grad = ge + (g - ge) * np.exp(-minutes / 8)
        np.testing.assert_allclose((oil + grad).max(), peaks[h, 1], rtol=0, atol=1e-5)
        o, g = oil[-1], grad[-1]


def test_interior_peak():
    a = np.array([35.0, -15.0])
    k = np.array([[0.9, 0.9], [1.0, 1.0]])
    on = np.ones_like(k, bool)
    gains = gains_for(0, -1)
    assert extrema(a, k, on, gains)[1, 1] > replay(gains, a, on, k)[1, 2] + 1e-4
