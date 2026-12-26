"""Paired reliability trade-offs: descriptive, not independent-hour inference."""
import numpy as np
import pandas as pd
MODES=('ranked','refined','adaptive')

def compare(frame,seed,scope,offset=0):
    if not len(frame) or not np.array_equal(frame.h,np.arange(offset,offset+len(frame))):raise ValueError('non-contiguous window')
    vals=frame[list(MODES)].to_numpy()
    if not np.isfinite(vals).all() or (vals < -1e-10).any():raise ValueError('invalid ENS')
    results=[]
    for mode,reference in (('refined','ranked'),('adaptive','ranked'),('adaptive','refined')):
        a=frame[mode].to_numpy();b=frame[reference].to_numpy();d=a-b
        for threshold in (1e-6,0.01,0.1,1.0):
            x=a>threshold;y=b>threshold
            results.append(dict(seed=seed,scope=scope,mode=mode,reference=reference,threshold_MWh=threshold,
                scored_hours=len(frame),start_score_hour=offset,ENS_delta_MWh=float(d.sum()),
                shortage_hours_delta=int(x.sum())-int(y.sum()),mode_only_hours=int((x&~y).sum()),reference_only_hours=int((y&~x).sum()),
                both_hours=int((x&y).sum()),mode_mean_shortage_MWh=float(a[x].mean()) if x.any() else np.nan,
                reference_mean_shortage_MWh=float(b[y].mean()) if y.any() else np.nan,
                mode_peak_MWh=float(a.max()),reference_peak_MWh=float(b.max()),
                mode_better_hours=int((d < -1e-8).sum()),mode_worse_hours=int((d > 1e-8).sum())))
    return results
