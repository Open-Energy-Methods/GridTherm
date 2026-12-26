"""Cross eight independent weather seeds with two latency schedules."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gt233"))
import annual

SEEDS = tuple(range(45907, 45923, 2))
OUT = Path("cache234")


def execute(job):
    seed, mode, latency = job
    # Each worker runs one trial at a time. Odd seeds reconstruct sampled plants.
    annual.SEED = seed
    name = f"{seed}-{mode}-{latency}"
    print("start", name, flush=True)
    row = annual.trial((mode, latency))
    annual.run.cache.atomic(OUT / (name + ".json"), annual.run.cache.encode(row))
    print("verified", name, flush=True)
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for physical checks")
    OUT.mkdir(exist_ok=True)
    jobs = [(s, m, l) for m in ("ranked", "refined", "adaptive")
            for s in SEEDS for l in ("sampled", "stress")]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(execute, jobs))
    frame = annual.pd.DataFrame(rows)
    for seed, group in frame.groupby("seed"):
        assert group.common_sha.nunique() == 1 and group.schedule_sha.nunique() == 2
        assert group.groupby("latency").schedule_sha.nunique().eq(1).all()
    assert frame.hours.eq(8760).all() and len(frame) == 48
    frame.to_csv(OUT / "campaign.csv", index=False)
