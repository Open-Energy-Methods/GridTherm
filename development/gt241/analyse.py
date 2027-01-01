"""Reconstruct the observer contrasts and signed errors without re-running dispatch."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "research/paper"
KEY = ["seed", "latency"]
METRICS = ["ens", "lole", "above_1", "inventory"]


def read_panels():
    return (pd.read_csv(HERE.parent / "gt234/campaign.csv", float_precision="round_trip"),
            pd.read_csv(HERE / "matched.csv", float_precision="round_trip"))


def contrasts(campaign, observed):
    expected = pd.MultiIndex.from_product(
        [range(45907, 45922, 2), ["sampled", "stress"]], names=KEY)
    modes = ["ranked", "refined", "adaptive"]
    if len(campaign) != 48 or not observed["mode"].eq("ranked").all():
        raise ValueError("unexpected policy inventory")
    panels = {m: campaign[campaign["mode"] == m] for m in modes}
    panels["observed"] = observed
    for name, raw in panels.items():
        d = raw.set_index(KEY).sort_index()
        if not d.index.equals(expected) or not d.hours.eq(8760).all():
            raise ValueError("incomplete or duplicated year")
        if not d[["over", "over_margin"]].eq(0).all().all():
            raise ValueError("thermal violation")
        if name != "ranked" and not d[["common_sha", "schedule_sha"]].equals(
                panels["ranked"][["common_sha", "schedule_sha"]]):
            raise ValueError("pairing mismatch")
        d["inventory"] = d.ens + .95 * (d.start_soc - d.end_soc)
        if not np.isfinite(d[METRICS]).all().all():
            raise ValueError("nonfinite endpoint")
        panels[name] = d
    return {m: (panels[m][METRICS] - panels["observed"][METRICS]).groupby(
        level="seed").mean() for m in modes}


def incidents():
    api = runpy.run_path(str(HERE.parent / "gt238/hybrid.py"))
    frame = api["api"]["inputs"]()
    changes = np.diff((frame.power_mva.to_numpy() > 1).astype(int))
    cuts = np.flatnonzero(changes) + 1
    cuts = cuts[cuts >= 208 * 60]
    np.testing.assert_array_equal(changes[cuts - 1], [1, -1])
    rows = []
    trace = {"minute": np.arange(60)}
    for on in (False, True):
        for ch, h, forecasts, _, _ in api["rolling"](frame, on):
            if h != 60:
                continue
            obs, _, _, point = forecasts.T
            idx = np.arange(208 * 60, len(obs) - h)
            history = np.round(np.abs(obs[h:] - point[:-h]), 8)
            # At minute i the last completed forecast was issued at i-h.
            radius = np.array([np.partition(history[i-h-719:i-h+1], 648)[648] for i in idx])
            error = np.round(obs[idx+h] - point[idx], 8)
            groups = [(idx < t) & (idx+h >= t) for t in cuts]
            crossing = groups[0] | groups[1]
            masks = [*groups, crossing, ~crossing, np.ones_like(crossing)]
            for group, mask in zip(["O7", "O8", "crossing", "stable", "all"], masks):
                q, w = error[mask], radius[mask]
                rows.append([on, ch, group, len(q), (abs(q) <= w).sum(), (q > w).sum(),
                             (q < -w).sum(), abs(q).mean(), (abs(q) <= w).mean(),
                             2*w.mean(), max(0., max(q-w))])
                if group in ("O7", "O8") and not on and ch == "lv":
                    trace[group] = q
                    trace[group + "radius"] = w
    return pd.DataFrame(rows, columns=["final_on", "channel", "group", "n", "inside",
                        "above", "below", "mae", "coverage", "mean_width", "worst_above"]), pd.DataFrame(trace)


def plot_data(delta):
    return pd.DataFrame({m + k: delta[m][k] for m in ("refined", "adaptive")
                         for k in ("ens", "above_1")}).reset_index()


def check():
    delta = contrasts(*read_panels())
    for name, d in delta.items():
        omit = (d.ens.sum() - d.ens) / 7
        print(name, d.mean().round(6).to_dict(), "negative years", (d < 0).sum().to_dict(),
              "ENS leave-one-out", omit.min(), omit.max())
    events, trace = incidents()
    pd.testing.assert_frame_equal(events, pd.read_csv(HERE / "switches.csv"),
                                  check_exact=False, atol=1e-6, rtol=0.)
    for name, data in [("years", plot_data(delta)), ("events", trace)]:
        pd.testing.assert_frame_equal(data, pd.read_csv(PAPER / (name + ".csv")),
                                      check_exact=False, atol=1e-6, rtol=0.)
    print("PASS signed errors and figure data")


if __name__ == "__main__":
    check()
