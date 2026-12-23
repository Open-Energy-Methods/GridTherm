"""Descriptive risk metrics from the independently audited matched scored prefix.

All windows are fully observed; runs touching either boundary are censored.
Selection of worst windows is policy-dependent, not a causal comparison.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
MODES = ("ranked", "refined", "adaptive")
THRESHOLDS = (1e-6, .1, 1.)
WINDOWS = (24, 168)


def evaluate(frame, thresholds=THRESHOLDS, windows=WINDOWS):
    hours = frame.h.to_numpy()
    if not len(hours) or not np.array_equal(hours, np.arange(len(hours))):
        raise ValueError("expected contiguous scored-hour index starting at zero")
    a = frame[list(MODES)].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a < -1e-8).any():
        raise ValueError("invalid ENS")
    a = np.maximum(a, 0)
    runs, summary, peaks = [], [], []
    for threshold in thresholds:
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("invalid threshold")
        for j, mode in enumerate(MODES):
            x = a[:, j]
            active = x > threshold
            changes = np.diff(np.r_[False, active, False].astype(int))
            starts, stops = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
            durations = stops - starts
            threshold_energy = float(x[active].sum())
            total = 0.
            for start, stop in zip(starts, stops):
                energy = float(x[start:stop].sum())
                total += energy
                runs.append(dict(mode=mode, threshold_MWh=threshold,
                                 start_scored_hour=int(start), stop_exclusive=int(stop),
                                 duration_hours=int(stop-start), ENS_MWh=energy,
                                 peak_hourly_ENS=float(x[start:stop].max()),
                                 left_censored=bool(start == 0),
                                 right_censored=bool(stop == len(x))))
            np.testing.assert_allclose(total, threshold_energy, atol=1e-8, rtol=0)
            assert durations.sum() == active.sum()
            summary.append(dict(mode=mode, threshold_MWh=threshold,
                                observed_runs=len(starts), hours=int(active.sum()),
                                ENS_in_runs_MWh=threshold_energy,
                                below_threshold_ENS_MWh=float(x[~active].sum()),
                                longest_observed_run_hours=int(durations.max(initial=0)),
                                runs_ge_24h=int((durations >= 24).sum()),
                                left_censored_runs=int((starts == 0).sum()),
                                right_censored_runs=int((stops == len(x)).sum())))
    for w in windows:
        if not isinstance(w, int) or w <= 0:
            raise ValueError("invalid window")
        if w > len(a):
            continue
        sums = np.vstack([np.convolve(a[:, j], np.ones(w), "valid")
                          for j in range(len(MODES))]).T
        for j, selector in enumerate(MODES):
            # Earliest tied maximum within 1e-8 MWh; ignore roundoff-scale
            # differences between windows with physically equal sums.
            peak = float(sums[:, j].max())
            start = int(np.flatnonzero(sums[:, j] >= peak - 1e-8)[0])
            for k, mode in enumerate(MODES):
                peaks.append(dict(window_hours=w, selecting_mode=selector, mode=mode,
                                  start_scored_hour=start, stop_exclusive=start+w,
                                  ENS_MWh=float(sums[start, k]),
                                  selected_mode_peak_MWh=peak,
                                  candidate_own_peak_MWh=float(sums[:, k].max()),
                                  complete_windows=len(sums)))
    return pd.DataFrame(runs,columns=["mode","threshold_MWh","start_scored_hour","stop_exclusive","duration_hours","ENS_MWh","peak_hourly_ENS","left_censored","right_censored"]), pd.DataFrame(summary), pd.DataFrame(peaks)


def analyze():
    frame = pd.read_csv(OUT.parent/"gt229"/"paired_hourly.csv.gz")
    audited = pd.read_csv(OUT.parent/"gt229"/"summary.csv").set_index("mode")
    for mode in MODES:
        assert len(frame) == audited.loc[mode, "hours"]
        np.testing.assert_allclose(frame[mode].sum(), audited.loc[mode,"ens"], rtol=0,atol=1e-7)
    for name, result in zip(("shortage_runs","shortage_duration_summary","rolling_window_peaks"),evaluate(frame)):
        result.to_csv(OUT/(name+".csv"),index=False)
        if name != "shortage_runs":
            print(result.to_string(index=False))


if __name__ == "__main__":
    analyze()
