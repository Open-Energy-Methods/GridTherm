"""Score a single aligned, equally spaced thermal episode in degrees Celsius."""
from math import isfinite
from statistics import fmean


def score(channel, times, observed, predicted, lower, upper):
    """Use elapsed seconds and the earliest maximum when peaks tie."""
    if channel not in ("top_oil", "direct_winding_probe"):
        raise ValueError("unsupported measurement channel")
    t, y, p, lo, hi = arrays = [
        list(map(float, a)) for a in (times, observed, predicted, lower, upper)
    ]
    n = len(t)
    if n < 2 or any(len(a) != n or not all(map(isfinite, a)) for a in arrays):
        raise ValueError("require aligned finite records")
    step = t[1] - t[0]
    if step <= 0 or not isfinite(step) or any(b-a != step for a, b in zip(t, t[1:])):
        raise ValueError("require regular increasing elapsed seconds")
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError("inverted interval")
    errors = [a-b for a, b in zip(p, y)]
    peak = y.index(max(y))
    return dict(channel=channel, samples=n, bias_c=fmean(errors),
                mae_c=fmean(map(abs, errors)),
                worst_underprediction_c=max(0., -min(errors)),
                observed_peak_error_c=errors[peak],
                peak_lag_s=t[p.index(max(p))]-t[peak],
                coverage=fmean(a <= b <= c for a, b, c in zip(lo, y, hi)),
                mean_width_c=fmean(b-a for a, b in zip(lo, hi)))
