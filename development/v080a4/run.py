from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import pandas as pd
from gridtherm.cigre_a4 import CONFIG, EVENTS, SEEDS, episode


def job(args):
    folder, seed, event, name, initial = args
    path = folder / f"{seed}_{event}_{name}.csv"
    if not path.exists():
        rows, _ = episode(seed, event, name, initial)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(path)
    data = pd.read_csv(path)
    if list(data.h) != list(
        range(0 if initial is None else 24, 24 if initial is None else 48)
    ):
        raise ValueError(path)
    return data


def run(folder, split, workers):
    folder.mkdir(exist_ok=True, parents=True)
    seeds = SEEDS[split]
    with ProcessPoolExecutor(workers) as pool:
        warm = list(pool.map(job, [(folder, s, "none", "warm", None) for s in seeds]))
        jobs = []
        for s, w in zip(seeds, warm):
            state = [
                [w[f"oil_end{i}"].iloc[-1], w[f"grad_end{i}"].iloc[-1]]
                for i in range(2)
            ]
            jobs.extend((folder, s, e, n, state) for e in EVENTS for n in CONFIG)
        for k, x in enumerate(pool.map(job, jobs)):
            print(split, k + 1, len(jobs), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("split", choices=SEEDS)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--folder", type=Path, default=Path("checkpoints"))
    opts = a.parse_args()
    run(opts.folder, opts.split, opts.workers)
