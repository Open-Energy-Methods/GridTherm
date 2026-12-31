"""GT-239. Rolling empirical bands and fallback audit for GT-238."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
hybrid = runpy.run_path(str(HERE.parent / "gt238/hybrid.py"))
WINDOW = 720
LOOKBACK = 60
ALPHA = .10
START = WINDOW + max(hybrid["LEADS"])


def mature(y, point, lead):
    """Absolute errors indexed by the minute their observation arrives."""
    if lead < 1 or len(y) != len(point):
        raise ValueError("invalid lead or alignment")
    return pd.Series(np.round(np.abs(hybrid["delayed_error"](y, point, lead)), 8))


def fallback(y, candidate, lead):
    """Choose persistence on ties, missing history or higher recent hybrid MAE."""
    recent = lambda point: mature(y, point, lead).rolling(LOOKBACK).mean().to_numpy()
    a, b = recent(candidate), recent(y)
    reason = np.select([~np.isfinite(candidate), ~np.isfinite(a+b), np.round(a, 8) >= np.round(b, 8)],
                       ["missing", "warmup", "recent_loss"], default="hybrid")
    return np.where(reason == "hybrid", candidate, y), reason


def radius(y, point, lead):
    return mature(y, point, lead).rolling(WINDOW).quantile(
        1-ALPHA, interpolation="higher").to_numpy()


def evaluate(t):
    # All methods start with empty error histories at the calibration split.
    cut = hybrid["CUT"]
    loaded = t.power_mva.to_numpy()[cut:] > 1
    count = np.cumsum(np.r_[False, loaded[1:] != loaded[:-1]])
    rows = []
    for on in (False, True):
        for ch, lead, forecasts, _, _ in hybrid["rolling"](t, on):
            y, _, _, h = forecasts[cut:].T
            selected, reason = fallback(y, h, lead)
            origin = np.arange(START, len(y)-lead)
            end = origin+lead
            crossing = count[end] != count[origin]
            if not len(origin) or not np.isfinite(y).all():
                raise ValueError("incomplete evaluation observations")
            for name, point in (("persistence", y), ("hybrid", h), ("fallback", selected)):
                r = radius(y, point, lead)[origin]
                err = np.round(y[end]-point[origin], 8)
                if not np.isfinite(r).all() or not np.isfinite(err).all():
                    raise ValueError("incomplete evaluation history")
                for group, mask in (("all", np.ones(len(end), bool)),
                                    ("crossing", crossing), ("stable", ~crossing)):
                    if not mask.any():
                        raise ValueError("empty diagnostic group")
                    e, w = err[mask], r[mask]
                    used = reason[origin[mask]]
                    rows.append(dict(final_on=on, channel=ch, lead=lead, method=name,
                        group=group, n=len(e), mae=np.abs(e).mean(),
                        coverage=(np.abs(e) <= w).mean(), mean_width=2*w.mean(),
                        above=int((e > w).sum()), below=int((e < -w).sum()),
                        worst_above=max(0., (e-w).max()),
                        interval_score=(2*w+2/ALPHA*np.maximum(np.abs(e)-w, 0)).mean(),
                        fallback_count=int((used != "hybrid").sum()) if name == "fallback" else 0))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    evaluate(hybrid["api"]["inputs"]()).to_csv(
        HERE/"scores.csv", index=False, float_format="%.8f")
