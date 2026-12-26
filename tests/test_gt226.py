import numpy as np
from gridtherm.thermal_gt226 import dispatch, experiment_inputs, plant, POLICIES
from gridtherm.thermal_gt225 import thermal
from gridtherm.thermal_gt224 import gains_for
from gridtherm.cigre_reliability_refine import matrices, trajectory


def inputs(n=80):
    a, d, r, c, _, _ = trajectory(44000, "shared_weather", hours=n - 24, warm=24)
    return (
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


def run(args, sensors, policy):
    return dispatch(gains_for(0, -2), *sensors, *POLICIES[policy], *args)


def test_plant_continuous():
    params = np.array([1.08, 1.10, 135.0, 10.0])
    t = np.linspace(0, 60, 3601)
    eo = 24 + params[0] * 60 * ((1 + 8.67 * 1.1**2) / 9.67) ** 0.8
    eg = params[1] * 1.1 * 16.4 * 1.1**1.6
    o = eo + (89.0 - eo) * np.exp(-t / params[2])
    g = eg + (9.0 - eg) * np.exp(-t / params[3])
    np.testing.assert_allclose(
        plant(89.0, 9.0, 1.1, 24.0, True, params),
        [o[-1], g[-1], o.max(), (o + g).max()],
        atol=1e-5,
        rtol=0,
    )


def test_bound_stress():
    args = inputs()
    s = experiment_inputs(44000, "stress", len(args[0]), 24)
    blind = run(args, s, "blind")
    interval = run(args, s, "interval")
    for f, _, _, z, truth in (blind, interval):
        assert np.isfinite(truth).all()
        assert not f[:, 9].any()
        assert z[:, [2, 10]].max() < 1e-7
        assert not z[:, 5].any()
    assert interval[3][:, 6:8].sum() > 0


def test_missing_matches_blind():
    args = inputs()
    p, off, b, noise, lat = experiment_inputs(44000, "sampled", len(args[0]), 24)
    s = (p, off, b, noise, np.full_like(lat, -1))
    blind = run(args, s, "blind")
    obs = run(args, s, "interval")
    for i in (0, 1, 2, 4):
        np.testing.assert_array_equal(blind[i], obs[i])
    assert not obs[3][:, 6:8].any()


def test_stale_and_duplicates():
    args = inputs()
    p, off, b, noise, lat = experiment_inputs(44000, "sampled", len(args[0]), 24)
    lat[:] = -1
    lat[4] = 0
    lat[5] = 1
    lat[6] = 3
    lat[7] = 3
    lat[8] = 3
    z = run(args, (p, off, b, noise, lat), "interval")[3]
    assert np.array_equal(np.flatnonzero(z[:, 6]), [4, 8])
    assert (z[5:8, 8] == [1, 2, 3]).all()
    assert z[8, 8] == 3


def test_no_future_leakage():
    args = inputs()
    p, off, b, noise, lat = experiment_inputs(44000, "stress", len(args[0]), 24)
    base = run(args, (p, off, b, noise, lat), "interval")
    noise[30:] = 0.75
    lat[30:] = 0
    changed = run(args, (p, off, b, noise, lat), "interval")
    for i in range(5):
        np.testing.assert_array_equal(base[i][:30], changed[i][:30])


def test_initial_error_and_measurement_bounds():
    args = inputs()
    p, off, b, noise, lat = experiment_inputs(44000, "stress", len(args[0]), 24)
    lat[:] = 0
    noise[:] = -0.75
    z = run(args, (p, off, b, noise, lat), "interval")[3]
    assert z[:, [2, 10]].max() < 1e-7
    z = run(args, (p, off, b, noise, lat), "point_0K")[3]
    assert z[0, 10] > 1.99
