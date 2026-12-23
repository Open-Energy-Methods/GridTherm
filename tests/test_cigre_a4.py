import numpy as np
import pytest
from gridtherm import cigre_a4 as m
from gridtherm.cigre_mpc_v080a3 import decide as prior


def case(h=0, soc=0.0, rating=None):
    d, g, t, a, state = m.inputs("hot", "none", hours=48)
    return (
        *m.forecast(d, g, t, a, h, min(48, h + 3)),
        state,
        np.full(2, soc),
        h,
        rating or m.Rating(),
        False,
    )


def test_base_matches_prior():
    x = case()
    for key in ("s", "f", "soc", "q"):
        np.testing.assert_allclose(m.decide(*x)[0][key], prior(*x)[0][key], atol=1e-8)


def test_terminal_drains():
    p, _, _ = m.decide(*case(47, 0.4))
    np.testing.assert_allclose(p["dis"][0], 0.4 * m.ETA, atol=1e-7)
    np.testing.assert_allclose(p["soc"][0], 0, atol=1e-7)


def test_infeasible_terminal_fails_closed():
    with pytest.raises(RuntimeError):
        m.decide(*case(47, 2.0))


def test_reactive_only():
    p, _, _ = m.decide(*case(18, rating=m.CONFIG["reactive"]))
    assert np.max(abs(p["q"])) > 1e-5
    for key in ("ch", "dis", "soc"):
        assert np.max(abs(p[key])) < 1e-8


def test_controls():
    conf = list(m.CONFIG.values())
    for i, attr in [(0, "inverter"), (2, "inverter"), (3, "power"), (4, "energy")]:
        assert [
            k for k in vars(conf[i]) if getattr(conf[i], k) != getattr(conf[i + 1], k)
        ] == [attr]
    assert not set(m.SEEDS["dev"]).intersection(m.SEEDS["holdout"])


def test_invalid_event():
    with pytest.raises(ValueError):
        m.episode(0, "wrong", "bare")
