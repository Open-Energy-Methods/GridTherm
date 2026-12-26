"""GT-237 retrospective residual decomposition. Never forecast with realized inputs."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "gt236"
api = runpy.run_path(str(BASE / "study.py"))
CUT = api["CUT"]


def direction_fit(x, g, p):
    """Fit 60-minute offset response fractions on calibration origins only."""
    lead = 60
    gap = api["target"](p, x[:-lead], False) - g[:-lead]
    change = g[lead:] - g[:-lead]
    rows = []
    for up in (False, True, None):
        keep = np.isfinite(change) & (((gap > 0) == up) if up is not None else True)
        a, b = gap[keep], change[keep]
        if not a.size or a@a == 0:
            raise ValueError("unexcited direction")
        fraction = np.clip((a@b)/(a@a), -np.expm1(-lead/1440), -np.expm1(-lead))
        tau = -lead/np.log1p(-fraction) if fraction < 1 else 1.
        rows.append((tau, len(a)))
    return rows


def diagnose():
    t = api["inputs"]()
    fits = pd.read_csv(BASE/"fits.csv")
    fits = fits[(fits.o1 == 0) & (fits.o4 == 0)].set_index("channel")
    p = fits.loc[["oil", "lv", "hv"], ["tau_min", "offset", "idle", "load_gain"]].to_numpy()
    y = t[["top_oil_c","lv_hot_c","hv_hot_c"]].to_numpy()
    loads = t.power_mva.to_numpy() > 1
    count = np.cumsum(np.r_[False, loads[1:] != loads[:-1]])
    rows = []
    for final_on in (False, True):
        x = api["features"](t, (0, 0), final_on)
        for j, channel in enumerate(("lv", "hv"), 1):
            g = y[:, j] - y[:, 0]
            (down, nd), (up, nu), (shared, _) = direction_fit(x[:CUT], g[:CUT], p[j])
            for lead in (1, 60, 240):
                origin = np.arange(CUT, len(y)-lead)
                end = origin + lead
                pred = api["forecast"](p, x[origin], y[origin], lead)
                error = pred[:, j]-y[end,j]
                oil_error = pred[:, 0]-y[end,0]
                gap = api["target"](p[j], x[origin], False)-g[origin]
                split = pred[:, 0] + g[origin] - np.expm1(-lead/np.where(gap > 0, up, down))*gap
                pooled = pred[:, 0] + g[origin] - np.expm1(-lead/shared)*gap
                # Diagnostic replay with actual intervening inputs, never future temperatures.
                state = y[origin].copy()
                for k in range(lead):
                    state = api["forecast"](p, x[origin+k], state, 1)
                crossing = count[end] != count[origin]
                regime = np.where(crossing, np.where(loads[origin], "stop", "start"),
                                  np.where(loads[origin], "loaded", "idle"))
                change = y[end,j]-y[origin,j]
                trend = np.where(change > 0, "warming", np.where(change < 0, "cooling", "flat"))
                for axis, labels in (("load", regime), ("trend", trend), ("total", np.repeat("all", len(end)))):
                    for label in np.unique(labels):
                        m = labels == label
                        def mae(v):
                            return np.mean(np.abs(v[m]))
                        rows.append(dict(final_on=final_on, channel=channel, lead=lead,
                            axis=axis, label=label, n=int(m.sum()), bias=error[m].mean(),
                            mae=mae(error), persistence=mae(change), oil_mae=mae(oil_error),
                            offset_mae=mae(error-oil_error), realized_mae=mae(state[:,j]-y[end,j]),
                            split_mae=mae(split-y[end,j]), tau_up=up, tau_down=down,
                            pooled_mae=mae(pooled-y[end,j]), tau_shared=shared, train_up=nu, train_down=nd))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    diagnose().to_csv(HERE/"residuals.csv", index=False, float_format="%.8f")
