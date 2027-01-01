"""Re-run the two ranked controls, compare with the frozen records, leave no caches."""
from pathlib import Path
import sys
import os
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gt233"))
import annual


def simulate(task):
    seed, latency, observed = task
    annual.SEED = seed
    cwd = Path.cwd()
    with TemporaryDirectory() as work:
        try:
            os.chdir(work)
            row = annual.trial(("ranked", latency), ranked_observer=observed)
        finally:
            os.chdir(cwd)
    return {k: v for k, v in row.items() if not k.endswith("_s") and k != "seconds"}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the historical runner")
    camp = pd.read_csv(HERE.parent / "gt234/campaign.csv", float_precision="round_trip")
    matched = pd.read_csv(HERE / "matched.csv", float_precision="round_trip")
    for observed, ref in [(True, matched), (False, camp[camp["mode"] == "ranked"])]:
        ref = ref.sort_values(["seed", "latency"]).reset_index(drop=True)
        tasks = [(s, l, observed) for s, l in zip(ref.seed, ref.latency)]
        assert len(set(tasks)) == len(tasks) == 16
        rows = [simulate(tasks[0])]
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows.extend(pool.map(simulate, tasks[1:]))
        actual = pd.DataFrame(rows)
        pd.testing.assert_frame_equal(actual, ref[actual.columns], check_dtype=False,
                                      check_exact=False, atol=1e-7, rtol=0.)
        print("PASS 16 ranked paths, observation enabled =", observed, flush=True)
