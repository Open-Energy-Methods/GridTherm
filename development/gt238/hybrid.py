"""GT-238 rolling-origin correction of GT-237 winding forecasts."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
prior = runpy.run_path(str(HERE.parent / "gt237/diagnose.py"))
api, CUT = prior["api"], prior["CUT"]
LEADS = (1, 60, 240)
METHODS = ("persistence", "physical", "rescale", "hybrid")


def delayed_error(observed, prediction, lag):
    """At t, use the error of the forecast issued at t-lag for t."""
    if lag < 1 or len(observed) != len(prediction):
        raise ValueError("invalid lag or alignment")
    result = np.full(len(observed), np.nan)
    result[lag:] = observed[lag:] - prediction[:-lag]
    return result


def correct(features, actual, physical, lead):
    """Fit standardized ridge on calibration targets strictly before CUT."""
    stop = CUT - lead
    if not 0 < lead < CUT or len(actual) < CUT or len(features) != len(actual):
        raise ValueError("invalid horizon or chronology")
    residual = actual[lead:CUT] - physical[:stop]
    good = np.isfinite(residual) & np.isfinite(features[:stop]).all(axis=1)
    x, y = features[:stop][good], residual[good]
    if len(y) <= x.shape[1]:
        raise ValueError("insufficient complete training rows")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("constant training feature")
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + .01*len(y)*np.eye(z.shape[1]), z.T @ (y-y.mean()))
    correction = (features-mean)/scale @ coef + y.mean()
    # Missing history falls back to the original physical forecast.
    return physical + np.where(np.isfinite(correction), correction, 0.), len(y)


def rolling(t, final_on):
    fits = pd.read_csv(prior["BASE"]/"fits.csv")
    fits = fits[(fits.o1 == 0) & (fits.o4 == 0)].set_index("channel")
    p = fits.loc[["oil", "lv", "hv"], ["tau_min", "offset", "idle", "load_gain"]].to_numpy()
    y = t[["top_oil_c", "lv_hot_c", "hv_hot_c"]].to_numpy()
    x = api["features"](t, (0, 0), final_on)
    for j, channel in enumerate(("lv", "hv"), 1):
        obs = y[:, j]
        gradient = obs - y[:, 0]
        down, up, _ = prior["direction_fit"](x[:CUT], gradient[:CUT], p[j])
        gap = api["target"](p[j], x, False) - gradient
        tau = np.where(gap > 0, up[0], down[0])

        def predict(h):
            oil = api["forecast"](p, x, y, h)[:, 0]
            return oil + gradient - np.expm1(-h/tau)*gap

        history = [delayed_error(obs, predict(h), h) for h in (1, 15, 60, 240)]
        for lead in LEADS:
            physical = predict(lead)
            features = np.column_stack([physical-obs, *history])
            control = features[:, :1].copy()
            control[~np.isfinite(features).all(axis=1)] = np.nan
            rescale, n0 = correct(control, obs, physical, lead)
            hybrid, n1 = correct(features, obs, physical, lead)
            yield channel, lead, np.column_stack([obs, physical, rescale, hybrid]), n0, n1


def study():
    t = api["inputs"]()
    loads = t.power_mva.to_numpy() > 1
    events = np.cumsum(np.r_[False, loads[1:] != loads[:-1]])
    rows = []
    for on in (False, True):
        for channel, lead, forecasts, n0, n1 in rolling(t, on):
            idx = np.arange(CUT, len(t)-lead)
            target = forecasts[idx+lead, 0]
            error = forecasts[idx] - target[:, None]
            if not np.isfinite(error).all():
                raise ValueError("missing evaluation record")
            cross = events[idx+lead] != events[idx]
            for label, mask in (("all", np.ones(len(idx), bool)), ("crossing", cross),
                                ("no_crossing", ~cross)):
                for method, e in zip(METHODS, error[mask].T):
                    rows.append(dict(final_on=on, channel=channel, lead=lead, group=label,
                                     method=method, n=len(e), train_rescale=n0, train_hybrid=n1,
                                     bias=e.mean(), mae=np.abs(e).mean(),
                                     rmse=np.sqrt(np.mean(e**2)), worst_under=max(0., -e.min())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    study().to_csv(HERE/"scores.csv", index=False, float_format="%.8f")
