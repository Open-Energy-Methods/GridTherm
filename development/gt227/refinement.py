"""Follow-up diagnostic, evaluate centered recertification on first two window seeds."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from run import study, JOBS
from report import verify

OUT = Path(__file__).parent
J = [(k, e, s, "refined") for k, e, s in JOBS if k == "window" and s in (45600, 45601)]
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        paths = list(pool.map(study, J))
    frames = [pd.read_csv(x, dtype={"event": str}) for x in paths]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(
        OUT / "refined.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    result = pd.DataFrame([verify(f, k, e, s, m) for f, (k, e, s, m) in zip(frames, J)])
    comp = pd.read_csv(OUT / "summary.csv", dtype={"event": str})
    merged = result.merge(
        comp[comp["mode"] == "observed"],
        on=["kind", "event", "seed", "regime"],
        suffixes=("_refined", "_base"),
    )
    merged["delta"] = merged.ens_refined - merged.ens_base
    merged["refined_hours"] = [
        int(f.status.str.endswith("_refined").sum()) for f in frames
    ]
    merged.to_csv(OUT / "refinement_summary.csv", index=False)
    print(
        merged[
            [
                "event",
                "seed",
                "ens_refined",
                "ens_base",
                "delta",
                "refined_hours",
                "hot_refined",
                "seconds_refined",
                "seconds_base",
            ]
        ].to_string(index=False)
    )
