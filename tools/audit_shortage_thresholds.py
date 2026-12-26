"""Cross-check archived hourly shortage counts and monthly totals for GT-231J."""
import csv
from math import isclose, isfinite
from pathlib import Path

PANEL = Path(__file__).resolve().parents[1] / "research" / "qualification_v090"
MODES = ("ranked", "refined", "adaptive")
THRESHOLDS = (1e-6, 0.01, 0.1, 1.0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keyed(path, key, expected):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {key(row): row for row in rows}
    require(len(data) == len(rows) and set(data) == set(expected), str(path))
    return data


def audit(panel=PANEL):
    totals = {t: dict.fromkeys(MODES, 0) for t in THRESHOLDS}
    for seed in range(45900, 45904):
        base = panel / str(seed)
        annual = keyed(base / "summary.csv", lambda r: r["mode"], MODES)
        monthly = keyed(base / "month.csv", lambda r: (r["mode"], int(r["month"])),
                        [(m, i) for m in MODES for i in range(1, 13)])
        paired = keyed(base / "paired_shortage_thresholds.csv",
                       lambda r: (r["mode"], float(r["threshold_MWh"])),
                       [(m, t) for m in MODES[1:] for t in THRESHOLDS])
        for mode, row in annual.items():
            label = f"{seed} {mode}"
            months = [monthly[mode, i] for i in range(1, 13)]
            require(int(row["seed"]) == seed and int(row["hours"]) == 8760, label)
            require(sum(int(x["hours"]) for x in months) == 8760, label)
            require(sum(int(x["shortage_hours"]) for x in months) == int(row["lole"]), label)
            energy = [float(x["ENS"]) for x in months]
            require(all(isfinite(x) and x >= 0 for x in energy), label)
            require(isclose(sum(energy), float(row["ens"]), abs_tol=1e-7, rel_tol=0), label)
        previous = dict.fromkeys(MODES, 8760)
        for t in THRESHOLDS:
            counts = {}
            for mode in MODES[1:]:
                row = paired[mode, t]
                label = f"{seed} {mode} {t}"
                a, b, c, d = [int(row[k]) for k in ("both_shortage", "mpc_only_shortage",
                                                      "ranked_only_shortage", "neither_shortage")]
                require(min(a, b, c, d) >= 0 and a+b+c+d == int(row["compared_hours"]) == 8760, label)
                require(counts.setdefault("ranked", a+c) == a+c, label)
                counts[mode] = a+b
                delta = float(annual[mode]["ens"]) - float(annual["ranked"]["ens"])
                require(isclose(float(row["overall_ENS_delta"]), delta, abs_tol=1e-7, rel_tol=0), label)
            for mode, count in counts.items():
                require(count <= previous[mode], f"{seed} {mode} nonmonotone counts")
                if t == THRESHOLDS[0]:
                    require(count == int(annual[mode]["lole"]), f"{seed} {mode} base count")
                totals[t][mode] += count
            previous = counts
    return totals


if __name__ == "__main__":
    print("threshold_MWh", *MODES)
    for threshold, counts in audit().items():
        print(threshold, *(counts[m] for m in MODES))
