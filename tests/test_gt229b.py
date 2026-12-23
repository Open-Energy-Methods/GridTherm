"""Regression tests for the lossless continuation codec."""
import importlib.util
from pathlib import Path
import copy
import pytest


def module():
    p=Path(__file__).resolve().parents[1]/"development"/"gt229b"/"assemble.py"
    spec=importlib.util.spec_from_file_location("gt229b_assemble",p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def data(m):
    base={"fingerprint":"f","rows":[{"h":0,"mode":"adaptive","v":1.2,"seconds":.1}]}
    tail=[{"h":1,"mode":"adaptive","v":2.5,"seconds":.2}]
    patch={"fingerprint":"f","mode":"adaptive","base_hours":1,"end_hours":2,
           "base_rows_sha256":m.digest(base["rows"]),
           "combined_rows_sha256":m.digest(base["rows"]+tail),"rows":tail}
    return base,patch

def test_lossless_roundtrip_and_idempotence():
    m=module(); base,p=data(m)
    merged=m.combine(base,p)
    assert merged["rows"]==base["rows"]+p["rows"]
    assert m.combine(merged,p)==merged
    newer=copy.deepcopy(merged)
    newer["rows"].append({"h":2,"mode":"adaptive","v":3.0,"seconds":.3})
    assert m.combine(newer,p)==newer

def test_bad_fingerprint_prefix_and_suffix():
    m=module(); base,p=data(m)
    q=copy.deepcopy(p);q["fingerprint"]="other"
    with pytest.raises(ValueError):m.combine(base,q)
    q=copy.deepcopy(p);q["rows"][0]["v"]+=1
    with pytest.raises(ValueError):m.combine(base,q)
    b=copy.deepcopy(base);b["rows"][0]["seconds"]+=1
    with pytest.raises(ValueError):m.combine(b,p)

def test_divergent_later_checkpoint():
    m=module(); base,p=data(m)
    merged=m.combine(base,p)
    merged["rows"][1]["v"]+=1
    with pytest.raises(ValueError):m.combine(merged,p)
