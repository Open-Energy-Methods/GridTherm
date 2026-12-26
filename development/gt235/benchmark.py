"""Fixed-parameter transient comparison with the archived Madshaven episode."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gridtherm.data import TRANSIENT, TRANSIENT_HEADERS, canonical, energised, event_labels


def advance(oil, gradient, ambient, load, on, minutes=1):
    if not np.isfinite(gradient).all() or not np.isfinite([oil, ambient, load, minutes]).all() or minutes <= 0 or load < 0:
        raise ValueError("invalid thermal step")
    oil_target = ambient + (60 * ((1 + 8.67 * load**2) / 9.67)**.8 if on else 0)
    grad_target = 1.1 * 16.4 * load**1.6 if on else 0
    return (oil + (oil_target-oil)*(-np.expm1(-minutes/180)),
            gradient + (grad_target-gradient)*(-np.expm1(-minutes/8)))


def replay(t, on):
    # Initialize each local probe offset once, including negative measured offsets.
    oil = t.top_oil_c.iloc[0]
    grad = np.array([t.lv_hot_c.iloc[0], t.hv_hot_c.iloc[0]]) - oil
    states = []
    for ambient, power, active in zip(t.ambient_c, t.power_mva, on, strict=True):
        states.append([oil, *(oil+grad)])
        oil, grad = advance(oil, grad, ambient, power/40, active)
    return np.array(states)


def benchmark():
    path = ROOT / "data/raw/energies-17-02898-s001.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "b7f8d20bd040bb77cac8aa2494a51acbf83be32f45f1990a6767f2978ec9c9c1":
        raise ValueError("unexpected supplement")
    t = canonical(pd.read_csv(path), TRANSIENT, TRANSIENT_HEADERS, True)
    h = t.index.total_seconds().to_numpy()/3600
    if not np.array_equal(np.diff(t.index.total_seconds(), prepend=-60), np.full(len(h),60)):
        raise ValueError("expected one-minute samples from zero")
    events = event_labels(t)
    rows = []
    for final_on in (False, True):
        pred = replay(t, energised(h, events, o8_on=final_on))
        for j, channel in enumerate(("top_oil_c", "lv_hot_c", "hv_hot_c")):
            obs = t[channel].to_numpy()
            for lead in (1, 60):
                persistence = t[channel].shift(lead).to_numpy()
                mask = (h >= 192) & np.isfinite(obs) & np.isfinite(persistence)
                error = pred[mask,j] - obs[mask]
                rows.append(dict(final_on=final_on, channel=channel, lag_min=lead, n=len(error),
                                 bias=error.mean(), mae=np.abs(error).mean(),
                                 worst_under=max(0., -error.min()),
                                 persistence_mae=np.abs(persistence[mask]-obs[mask]).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    benchmark().to_csv(sys.stdout, index=False, float_format="%.6f")
