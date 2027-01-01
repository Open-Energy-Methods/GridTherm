"""Reproduce the two report figures from the archived tables."""
from pathlib import Path
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEV = HERE.parent / "development"
mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "GridTherm",
                     "font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "text.color": "#142b42", "axes.labelcolor": "#142b42",
                     "xtick.color": "#142b42", "ytick.color": "#142b42"})
blue, orange = "#156784", "#b7471a"


def save(fig, name):
    fig.savefig(HERE / (name+".svg"), metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)


def draw():
    data = pd.read_csv(DEV / "gt234/summary.csv")
    scores = pd.read_csv(DEV / "gt239/scores.csv")
    scores = scores[(~scores.final_on) & (scores.lead == 60) & (scores.method == "hybrid")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    a.set_title("A   Annual shortage hours vs ranked", loc="left", weight="bold", pad=16)
    a.axvline(0, color="#7d8f9e", lw=1)
    for mode, color, shift, shape in (("refined", blue, -.14, "o"), ("adaptive", orange, .14, "s")):
        d = data[data["mode"] == mode].set_index("metric").loc[
            ["lole", "above_001", "above_01", "above_1"]]
        x = d["mean"]
        a.errorbar(x, np.arange(4)+shift, xerr=[x-d.low, d.high-x], fmt=shape,
                   capsize=3, color=color, label=mode.capitalize())
    a.set_yticks(range(4), ["0.000001", "0.01", "0.1", "1"])
    a.set_ylim(3.65, -.55)
    a.set_ylabel("Threshold (MWh)")
    a.set_xlabel("Change in hours per year")
    a.legend(frameon=False, loc="lower right")
    b.set_title("B   One-hour interval coverage", loc="left", weight="bold", pad=16)
    b.axvline(90, color="#536577", ls="--", lw=1)
    for channel, color, shift in (("lv", blue, -.17), ("hv", orange, .17)):
        x = 100*scores[scores.channel == channel].set_index("group").loc[
            ["all", "stable", "crossing"], "coverage"]
        bars = b.barh(np.arange(3)+shift, x, height=.28, color=color)
        for bar, value in zip(bars, x):
            b.text(1.5, bar.get_y()+.14, f"{channel.upper()}  {value:.1f}%" if value > 30 else "",
                   va="center", color="white", weight="bold")
            if value <= 30:
                b.text(value+2, bar.get_y()+.14, f"{channel.upper()}  {value:.1f}%",
                       va="center", color=color, weight="bold")
    b.set_yticks(range(3), ["All", "No crossing", "Crossing"])
    b.set_ylim(2.5, -.5)
    b.set_xlim(0, 100)
    b.set_xlabel("Coverage (%)   ·   dashed line at 90%")
    save(fig, "endpoints_v1")
    cases = json.loads((DEV / "gt240/stress.json").read_text())
    values = sorted((r["ens_mwh"], r["case"]) for r in cases if r["hours"] == 8)
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for i, (x, name) in enumerate(values):
        ax.barh(i, x, height=.63, color=orange if name in ("combined", "outages") else blue)
        ax.text(x+1, i, f"{x:.2f}", va="center")
    ax.set_yticks(range(len(values)), [s.replace("_"," ").capitalize() for _, s in values])
    ax.set_xlim(0, 98)
    ax.set_xlabel("Energy not served over eight hours (MWh)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dde6ea")
    save(fig, "stress_v1")


if __name__ == "__main__":
    draw()
