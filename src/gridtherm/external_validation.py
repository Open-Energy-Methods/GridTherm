"""Locked paired scoring for independently supplied external predictions and observations.
This does not certify target withholding or generate predictions for an unidentified device.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from .uncertainty import interval_metrics
PKEY=['origin','horizon_h','target','model']; TKEY=['timestamp','target']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def score(pred,truth):
    p=pred.copy();t=truth.copy();req=PKEY+['timestamp','mean','lo90','hi90'];
    if not set(req).issubset(p) or not set(TKEY+['value']).issubset(t):raise ValueError('schema missing required fields')
    # ISO offset-aware timestamps are normalized to UTC; reject timezone-naive stamps.
    for frame,cols in [(p,['origin','timestamp']),(t,['timestamp'])]:
        for c in cols:
            if any(pd.Timestamp(x).tzinfo is None for x in frame[c]):raise ValueError('timestamp timezone required')
            frame[c]=pd.to_datetime(frame[c],utc=True)
    if p.duplicated(PKEY).any() or t.duplicated(TKEY).any():raise ValueError('duplicate keys')
    if not np.isfinite(p[['horizon_h','mean','lo90','hi90']]).all().all() or (p.horizon_h<=0).any() or (p.lo90>p.hi90).any():raise ValueError('invalid forecast')
    if not (p.timestamp==p.origin+pd.to_timedelta(p.horizon_h,unit='h')).all():raise ValueError('timestamp/horizon mismatch')
    if len(p)==0 or len(t)==0:raise ValueError('empty evaluation')
    # Complete pairing: every candidate covers the exact same origin/horizon/target set.
    keys=['origin','horizon_h','target','timestamp'];sets=[set(g[keys].itertuples(index=False,name=None)) for _,g in p.groupby('model')]
    if any(s!=sets[0] for s in sets):raise ValueError('candidate targets differ')
    z=p.merge(t,on=TKEY,how='left',validate='many_to_one',indicator=True)
    if (z._merge!='both').any():raise ValueError('missing target keys; provide rows with NaN for genuinely unobserved values')
    if np.isinf(z.value.to_numpy(float)).any():raise ValueError('infinite target')
    results=[]
    for key,g in z.groupby(['target','horizon_h','model']):
        m=np.isfinite(g.value.to_numpy(float));r=interval_metrics(g.value.to_numpy()[m],g['mean'].to_numpy()[m],g.lo90.to_numpy()[m],g.hi90.to_numpy()[m]) if m.any() else dict(n=0,rmse=None,mae=None,bias=None,coverage90=None,width90=None,interval_score90=None)
        results.append(dict(zip(['target','horizon_h','model'],key),missing_truth=int((~m).sum()),**r))
    return pd.DataFrame(results)

def main():
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--predictions',required=True);a.add_argument('--truth',required=True);a.add_argument('--output',required=True);a.add_argument('--frozen-prediction-sha256',required=True);args=a.parse_args()
    if sha(args.predictions)!=args.frozen_prediction_sha256:raise ValueError('prediction hash differs from pre-unblinding commitment')
    p=pd.read_csv(args.predictions);t=pd.read_csv(args.truth);m=score(p,t);o=Path(args.output);o.mkdir(parents=True,exist_ok=False);m.to_csv(o/'paired_metrics.csv',index=False);(o/'evaluation_manifest.json').write_text(json.dumps(dict(predictions_sha256=sha(args.predictions),truth_sha256=sha(args.truth),metrics_sha256=sha(o/'paired_metrics.csv'),warning='No proof of blinding or independent hardware from scoring alone.'),indent=2));print(m.to_string(index=False))
if __name__=='__main__':main()
