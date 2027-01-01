"""Annual development block. Run from repository root with assertions enabled."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "development/gt228"), str(ROOT / "src")]
import run
import report
import numpy as np
import pandas as pd
from run import dispatch, gains_for, matrices, replay_mpc

# An odd development seed lets the original verifier reconstruct the sampled plant.
SEED = 45905
DAY = "full"


def shortened_count(status):
    return int(status.str.startswith("shortened").sum())


def trial(job, *, ranked_observer=False):
    mode, latency = job
    if ranked_observer and mode != "ranked":
        raise ValueError("observer sensitivity requires ranked mode")
    seed = SEED
    d, g, t, a, c, warm = run.case_inputs("annual", DAY, seed)
    base = run.experiment_inputs(seed, "sampled", len(a), warm)
    delays = run.experiment_inputs(seed, latency, len(a), warm)[-1]

    sensor = (*base[:-1], delays)

    def digest(arrays):
        return sha256(b"".join(x.tobytes() for x in arrays)).hexdigest()

    common = (d, g, a, c, *sensor[:-1])
    key = digest(common)
    schedule = digest([delays])
    cache = run.cache
    job_id = ("annual", DAY, seed, mode)
    fingerprint = cache.identity(job_id, (d,g,t,a,c,warm), sensor, __file__)
    folder = Path("cache241" if ranked_observer else "cache233") / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    cp = folder / f"{mode}-{latency}.json.gz"
    writes = []
    recovery = 0.0
    start = perf_counter()
    assert len(a) == 9480 and warm == 720
    if mode == "ranked":
        f, s, k, z, truth = dispatch(
            gains_for(seed, -2),
            *sensor,
            2 if ranked_observer else 0,
            1.0,
            a,
            d,
            g,
            *matrices(c),
            True,
            True,
            np.array([4, 9]),
            warm,
            0.0,
            0,
            0.0,
            True,
            True,
        )
        assert not f[:, 9].any() and z[:, [2, 10]].max() < 1e-7 and not z[:, 5].any()
        assert z[:, 0].max() < 94 + 1e-7 and z[:, 1].max() < 109 + 1e-7
        df = pd.DataFrame(
            dict(
                h=np.arange(len(a)),
                mode=mode,
                score=np.arange(len(a)) >= warm,
                ens=f[:, 0],
                oil=z[:, 0],
                hot=z[:, 1],
                over=z[:, 5] > 0,
                over_margin=(z[:, 0] > 94 + 1e-7) | (z[:, 1] > 109 + 1e-7),
                ctrl_hot=f[:, 2],
                ctrl_oil=f[:, 1],
                pre_under=z[:, 10],
                post_under=z[:, 2],
                soc=f[:, 8],
                charge=f[:, 6],
                discharge=f[:, 7],
                status="ranked",
                seconds=0.0,
            )
        )
        for j in range(14):
            df[f"p{j+1}"] = s[:, j].real
            df[f"q{j+1}"] = s[:, j].imag
        for j in range(2):
            df[f"curr{j}"] = k[:, j]
            df[f"k{j}"] = f[:, 13 + j]
            df[f"true_oil{j}"] = truth[1:, j, 0]
            df[f"true_grad{j}"] = truth[1:, j, 1]
    else:
        def resume():
            return cache.resume(cp, fingerprint, job_id, len(a), warm)

        def save(rows):
            before = perf_counter()
            cache.checkpoint(cp, fingerprint, rows)
            writes.append(perf_counter() - before)
            print(mode, latency, len(rows), file=sys.stderr, flush=True)

        def simulate(prefix, callback):
            return replay_mpc(d, g, t, a, sensor, mode, warm=warm,
                              prefix=prefix, checkpoint=callback)

        rows = simulate(resume() if cp.exists() else None, save)
        # Reconstruct the last day from disk and compare every non-timing field.
        before = perf_counter()
        disk = resume()
        assert cache.encode(disk) == cache.encode(rows)
        repeated = simulate(disk[:-24], None)
        for left, right in zip(rows[-24:], repeated[-24:], strict=True):
            assert {k:v for k,v in left.items() if k != "seconds"} == {
                k:v for k,v in right.items() if k != "seconds"}
        recovery = perf_counter() - before
        df = pd.DataFrame(rows)
    elapsed = perf_counter() - start
    assert digest(common) == key and digest([delays]) == schedule
    args = ("annual", DAY, seed)
    row = report.verify(df, *args, mode)
    # Preserve the frozen GT-227 verifier and count qualified status names here.
    row["shortened"] = shortened_count(df.status)
    if mode != "ranked":
        report.independent_bus_check(df, *args)
    assert row.pop("regime") == "sampled"
    scored = df.ens[df.score]
    from gridtherm.cigre_der import ETA
    flags = scored.to_numpy() > 1e-6
    boundaries = np.diff(np.r_[0, flags, 0])
    durations = np.flatnonzero(boundaries == -1) - np.flatnonzero(boundaries == 1)
    df.to_csv(folder / f"{mode}-{latency}.csv.gz", index=False)
    return dict(**row, episodes=len(durations), longest=int(durations.max(initial=0)),
                credited_all=row["all_ens"]-ETA*row["end_soc"],
                margin=min(94-row["oil"],109-row["hot"]),
                tags=run.cache.encode(df.status.value_counts().to_dict()).decode(),
                writes=len(writes), checkpoint_s=sum(writes), recovery_s=recovery,
                audit_export_s=perf_counter()-start-elapsed, latency=latency, common_sha=key, schedule_sha=schedule,
                missing=int((delays < 0).sum()), delayed=int((delays > 0).sum()),
                above_001=int((scored > .01).sum()), above_01=int((scored > .1).sum()),
                above_1=int((scored > 1).sum()), peak=scored.max(),
                repairs=int(df.status.str.contains("_repair").sum()), wall_s=elapsed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the replay audit")
    jobs = [(m, l) for m in run.MODES for l in ("sampled", "stress")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        result = pd.DataFrame(pool.map(trial, jobs))
    assert result.common_sha.nunique() == 1
    assert result.schedule_sha.nunique() == 2
    assert result.groupby("latency").schedule_sha.nunique().eq(1).all()
    assert result.hours.eq(8760).all()
    result.to_csv(sys.stdout, index=False)
