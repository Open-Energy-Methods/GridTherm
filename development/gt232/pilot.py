"""One synthetic timing window. Run from repository root with assertions enabled."""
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
SEED = 45899
DAY = "200"


def trial(job):
    mode, latency = job
    seed = SEED
    d, g, t, a, c, warm = run.case_inputs("window", DAY, seed)
    base = run.experiment_inputs(seed, "sampled", len(a), warm)
    delays = run.experiment_inputs(seed, latency, len(a), warm)[-1]
    delays[warm + 5:warm + 17] = -1
    sensor = (*base[:-1], delays)

    def digest(arrays):
        return sha256(b"".join(x.tobytes() for x in arrays)).hexdigest()

    common = (d, g, a, c, *sensor[:-1])
    key = digest(common)
    schedule = digest([delays])
    start = perf_counter()
    if mode == "ranked":
        f, s, k, z, truth = dispatch(
            gains_for(seed, -2),
            *sensor,
            0,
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
        df = pd.DataFrame(replay_mpc(d, g, t, a, sensor, mode, warm=warm))
    elapsed = perf_counter() - start
    assert digest(common) == key and digest([delays]) == schedule
    args = ("window", DAY, seed)
    row = report.verify(df, *args, mode)
    if mode != "ranked":
        report.independent_bus_check(df, *args)
    assert row.pop("regime") == "sampled"
    scored = df.ens[df.score]
    return dict(**row, latency=latency, common_sha=key, schedule_sha=schedule,
                missing=int((delays < 0).sum()), delayed=int((delays > 0).sum()),
                above_001=int((scored > .01).sum()), above_01=int((scored > .1).sum()),
                above_1=int((scored > 1).sum()), peak=scored.max(),
                repairs=int(df.status.str.contains("_repair").sum()), wall_s=elapsed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the replay audit")
    jobs = [(m, l) for m in run.MODES for l in ("sampled", "stress")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = pd.DataFrame(pool.map(trial, jobs))
    assert result.common_sha.nunique() == 1
    assert result.schedule_sha.nunique() == 2
    assert result.groupby("latency").schedule_sha.nunique().eq(1).all()
    assert result.hours.eq(72).all()
    result.to_csv(sys.stdout, index=False)
