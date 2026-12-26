"""Validate the development block and compute within-schedule differences."""
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(rows, seed=45905):
    schedules = ("sampled", "stress")
    policies = ("ranked", "refined", "adaptive")
    index = {(r["latency"], r["mode"]): r for r in rows}
    check(len(rows) == 6 and set(index) == set(product(schedules, policies)), "incomplete block")
    check(len({r["common_sha"] for r in rows}) == 1, "unpaired inputs")
    check(len({r["schedule_sha"] for r in rows}) == 2, "identical schedules")
    pairs = []
    for schedule in schedules:
        ref = index[schedule, "ranked"]
        for policy in policies:
            r = index[schedule, policy]
            check(all(r[k] == ref[k] for k in ("schedule_sha", "missing", "delayed")), "unpaired schedule")
            check((r["kind"], r["event"], r["seed"], r["hours"]) ==
                  ("annual", "full", str(seed), "8760"), "unexpected case")
            counts = [int(r[k]) for k in ("lole", "above_001", "above_01", "above_1")]
            check(8760 >= counts[0] >= counts[1] >= counts[2] >= counts[3] >= 0, "threshold order")
            check(0 <= int(r["longest"]) <= counts[0] and
                  0 <= int(r["episodes"]) <= counts[0], "episode count")
            check(int(r["over"]) == int(r["over_margin"]) == 0 and
                  float(r["margin"]) >= -1e-7, "thermal violation")
            check(sum(json.loads(r["tags"]).values()) == 9480, "status coverage")
            check(0 <= float(r["peak"]) <= float(r["ens"]) + 1e-7, "energy")
            if policy == "ranked":
                continue
            check(float(r["recovery_s"]) > 0, "missing restart check")
            pair = dict(latency=schedule, mode=policy)
            for k in ("ens", "lole", "above_001", "above_01", "above_1", "episodes",
                      "longest", "peak", "credited_all", "margin", "end_soc"):
                delta = float(r[k]) - float(ref[k])
                check(math.isfinite(delta), "nonfinite difference")
                pair[k] = round(delta, 8)
            pairs.append(pair)
    return pairs


if __name__ == "__main__":
    with Path(__file__).with_name("annual.csv").open(newline="") as stream:
        pairs = compare(list(csv.DictReader(stream)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(pairs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
