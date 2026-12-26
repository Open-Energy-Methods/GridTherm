"""GT-236 chronological calibration and frozen-input forecasts."""
from pathlib import Path
import hashlib
import itertools
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gridtherm.data import canonical, TRANSIENT, TRANSIENT_HEADERS, event_labels, energised

CUT = 192 * 60
NAMES = ("oil", "lv", "hv")


def inputs():
    path = ROOT / "data/raw/energies-17-02898-s001.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "b7f8d20bd040bb77cac8aa2494a51acbf83be32f45f1990a6767f2978ec9c9c1":
        raise ValueError("unexpected supplement")
    t = canonical(pd.read_csv(path), TRANSIENT, TRANSIENT_HEADERS, True)
    if not np.array_equal(t.index.total_seconds(), np.arange(15841)*60):
        raise ValueError("invalid chronology")
    return t


def features(t, shifts, final_on):
    # Use only transitions already observed and the two assumed schedule times.
    loaded = t.power_mva.to_numpy() > 1
    transitions = np.cumsum(np.r_[False, loaded[1:] != loaded[:-1]])
    h = np.arange(len(t))/60
    on = (loaded | ((transitions == 0) & (h < 12 + shifts[0]))
          | ((transitions == 2) & (h >= 108 + shifts[1]))
          | ((transitions == 6) & final_on))
    return np.column_stack([t.ambient_c, on, on*(t.power_mva/40)**2])


def target(p, x, oil):
    return (x[:, 0] if oil else 0.) + p[1] + p[2]*x[:, 1] + p[3]*x[:, 2]


def fit(x, y, oil):
    valid = np.isfinite(y)
    if not valid[0] or valid.sum() < 5 or not np.isfinite(x).all():
        raise ValueError("invalid calibration data")

    def residual(p):
        a = np.exp(-1/p[0])
        sim = lfilter([1-a], [1, -a], target(p, x[:-1], oil), zi=[a*y[0]])[0]
        return (sim-y[1:])[valid[1:]]

    lower = [1, -30, 0 if oil else -40, 0]
    upper = [1440, 30, 60, 300]
    result = least_squares(residual, [180 if oil else 8, 0, 8 if oil else -5, 60],
                           bounds=(lower, upper), x_scale="jac")
    if not result.success:
        raise RuntimeError(result.message)
    jac = result.jac
    norms = np.linalg.norm(jac, axis=0)
    scaled = jac / np.where(norms > 0, norms, 1)
    return result.x, dict(rank=np.linalg.matrix_rank(scaled),
                          condition=np.linalg.cond(scaled),
                          min_column_norm=norms.min(),
                          bound_count=np.count_nonzero(result.active_mask),
                          train_rmse=np.sqrt(np.mean(result.fun**2)))


def forecast(params, x, y, lead):
    """Propagate only the state and forcing available at each origin."""
    if lead <= 0 or len(x) != len(y):
        raise ValueError("invalid horizon or alignment")
    out = np.empty_like(y, dtype=float)
    for j, p in enumerate(params):
        start = y[:, j] if j == 0 else y[:, j]-y[:, 0]
        out[:, j] = start + (-np.expm1(-lead/p[0]))*(target(p, x, j == 0)-start)
    out[:, 1:] += out[:, :1]
    return out


def study():
    t = inputs()
    y = t[["top_oil_c", "lv_hot_c", "hv_hot_c"]].to_numpy()
    train = y[:CUT].copy()
    train[:, 1:] -= train[:, :1]
    fits, scores = [], []
    for shifts in itertools.product((-2, 0, 2), repeat=2):
        x = features(t, shifts, False)
        params = []
        for j, name in enumerate(NAMES):
            p, diag = fit(x[:CUT], train[:, j], j == 0)
            params.append(p)
            fits.append(dict(o1=shifts[0], o4=shifts[1], channel=name, tau_min=p[0],
                             offset=p[1], idle=p[2], load_gain=p[3], **diag))
        for final_on in (False, True):
            x = features(t, shifts, final_on)
            for lead in (1, 60, 240):
                start, end = y[CUT:-lead], y[CUT+lead:]
                pred = forecast(params, x[CUT:-lead], start, lead)
                for j, name in enumerate(NAMES):
                    mask = np.isfinite(start[:, j]) & np.isfinite(end[:, j]) & np.isfinite(start[:, 0])
                    error = (pred[:, j]-end[:, j])[mask]
                    ref = (start[:, j]-end[:, j])[mask]
                    scores.append(dict(o1=shifts[0], o4=shifts[1], final_on=final_on,
                                       lead=lead, channel=name, n=len(error), bias=error.mean(),
                                       mae=np.abs(error).mean(), worst_under=max(0., -error.min()),
                                       persistence_mae=np.abs(ref).mean(),
                                       delta_mae=np.abs(error).mean()-np.abs(ref).mean()))
    return pd.DataFrame(fits), pd.DataFrame(scores)


if __name__ == "__main__":
    for name, table in zip(("fits", "scores"), study()):
        table.to_csv(Path(__file__).with_name(name+".csv"), index=False, float_format="%.8f")
