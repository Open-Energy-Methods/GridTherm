"""Immutable input checks, canonical schemas, explicit event uncertainty."""
from pathlib import Path
import hashlib
import zipfile
import numpy as np
import pandas as pd

HASHES = {'Barug2025_calculated.csv':'a84bf4facad907bae75819c149d0f109',
          'Barug2025_sensordata.csv':'5d81840a2f901f04fded98c3e1097b6e',
          'zenodo_README.txt':'c51a9cfca8dd646469d7b2db984e3f24'}
ANNUAL = ['voltage_kv','current_a','ambient_c','top_oil_c','bottom_oil_c','hv_mid_c','lv_mid_c','hv_hot_c','lv_hot_c','clamp_kn','clamp_mpa']
CALC = ['top_oil_c','bottom_oil_c','hv_average_c','lv_average_c','core_average_c','clamp_change_kn']
TRANSIENT = ['power_mva','clamp_mpa','top_oil_c','ambient_c','bottom_oil_c','radiator_in_c','radiator_out_c','lv_hot_c','hv_hot_c','lv_mid_c','hv_mid_c']
ANNUAL_HEADERS = ['Voltage [kV]','Current [A]','Ambient [degC]','Top oil [degC]','Bottom oil [degC]','Mid-spot HV [degC]','Mid-spot LV [degC]','Hot-spot HV [degC]','Hot-spot LV [degC]','Clamping force [kN]','Clamping pressure [MPa]']
CALC_HEADERS = ['Top oil (calculated) [degC]','Bottom oil (calculated) [degC]','HV average (calculated) [degC]','LV average (calculated) [degC]','Core average (calculated) [degC]','Clamping force change (calculated) [kN]']
TRANSIENT_HEADERS = ['Power [MVA]','Clamp press [MPa]','Top oil [°C]','Ambient [°C]','Bottom oil [°C]','Radiator in [°C]','Radiator out [°C]','Hot-spot LV [°C]','Hot-spot HV [°C]','Mid-spot LV [°C]','Mid-spot HV [°C]']

def verify(root):
    out = {}
    for name in [*HASHES,'energies-17-02898-s001.zip']:
        raw = (Path(root)/name).read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        if name in HASHES and md5 != HASHES[name]:
            raise ValueError(f'Checksum mismatch: {name}')
        out[name] = {'bytes':len(raw),'md5':md5,'sha256':hashlib.sha256(raw).hexdigest(),'publisher_md5_verified':name in HASHES}
    return out

def canonical(df, names, headers, elapsed=False):
    if list(df.columns) != ['Timestamp',*headers]:
        raise ValueError(f'Unexpected schema: {list(df.columns)}')
    stamp = df.pop('Timestamp')
    df.columns = names
    df = df.apply(pd.to_numeric, errors='raise')
    df.index = pd.to_timedelta(stamp) if elapsed else pd.to_datetime(stamp,errors='raise')
    df.index.name = 'elapsed' if elapsed else 'timestamp_local_unspecified'
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError('Non-monotonic or duplicate timestamps')
    if np.isinf(df.to_numpy()).any():
        raise ValueError('Infinite observations')
    return df

def load(root):
    root = Path(root)
    verify(root)
    a = canonical(pd.read_csv(root/'Barug2025_sensordata.csv'),ANNUAL,ANNUAL_HEADERS)
    c = canonical(pd.read_csv(root/'Barug2025_calculated.csv'),CALC,CALC_HEADERS)
    with zipfile.ZipFile(root/'energies-17-02898-s001.zip') as z:
        with z.open('energies-2989204-supplementary.csv') as f:
            t = canonical(pd.read_csv(f),TRANSIENT,TRANSIENT_HEADERS,True)
    if not a.index.equals(c.index):
        raise ValueError('Calculated timestamps differ from measured timestamps')
    return a,c,t

def event_labels(t):
    """Six power transition times from CSV, two no-load labels approximated from Fig. 5.
    O8 source caption and narrative disagree; status handled as sensitivity.
    """
    loaded = t.power_mva > 1.0
    change = loaded.ne(loaded.shift(fill_value=bool(loaded.iloc[0])))
    h = t.index[change].total_seconds()/3600
    if len(h) != 6 or not np.array_equal(loaded[change].to_numpy(),[True,False,True,False,True,False]):
        raise ValueError('Unexpected loading sequence')
    hours = [12.0,h[0],h[1],108.0,h[2],h[3],h[4],h[5]]
    return pd.DataFrame({'event':[f'O{i}' for i in range(1,9)],'elapsed_h':hours,
      'energised_after':[0,1,0,1,1,0,1,0],
      'basis':['Fig. 5 approximate','CSV power transition','CSV power transition','Fig. 5 approximate',*['CSV power transition']*4],
      'uncertainty':['approx ±2 h','1-min sampling','1-min sampling','approx ±2 h','1-min sampling','1-min sampling','1-min sampling','1-min sampling; energisation ambiguous']})

def energised(hours, events, shift_h=0., o8_on=False):
    hours=np.asarray(hours)
    out=np.ones_like(hours,dtype=float)
    for row in events.itertuples():
        h=row.elapsed_h+(shift_h if row.event in ('O1','O4') else 0)
        state=1 if row.event=='O8' and o8_on else row.energised_after
        out[hours>=h]=state
    return out

def metrics(pred,obs):
    p,o=np.asarray(pred),np.asarray(obs)
    mask=np.isfinite(p)&np.isfinite(o)
    d=p[mask]-o[mask]
    return {'n':int(mask.sum()),'rmse':float(np.sqrt(np.mean(d*d))),'mae':float(np.mean(np.abs(d))),'bias':float(np.mean(d))}
