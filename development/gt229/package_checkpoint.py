"""Package an audited GT-229 snapshot on top of the immutable GT-228 overlay."""
from pathlib import Path
import hashlib,zipfile
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()

def build(dest,delta=False):
    s=pd.read_csv(OUT/"summary.csv")
    v=pd.read_csv(OUT/"resume_validation.csv")
    with zipfile.ZipFile(ROOT.parent/"GridTherm_v0.7.0-final.zip") as z:
        names=[n for n in z.namelist() if not n.endswith("/")]
        assert len(names)==669
        assert all((ROOT.parent/n).read_bytes()==z.read(n) for n in names)
    with zipfile.ZipFile(ROOT.parent/"GridTherm_GT228_cumulative.zip") as z:
        old=[n for n in z.namelist() if not n.endswith("/")]
        assert len(old)==115
        assert all((ROOT/n).read_bytes()==z.read(n) for n in old)
    n=int(s.matched_hours.min())
    assert len(s)==3 and n==int(s.matched_hours.max())
    import gzip,json
    for mode in ("adaptive","refined"):
        with gzip.open(OUT/"checkpoints"/f"annual_full_45900_{mode}.csv.checkpoint.json.gz","rt") as fp:
            obj=json.load(fp)
        assert len(obj["rows"])==int(v.loc[v["mode"]==mode,"checkpoint_length"].iloc[0])
        assert len(obj["rows"])>=n
    result=["# Published checkpoint status","",
            f"Matched chronological hours: {n} of 9480, including 720 warm-up hours.",
            f"Matched scored hours: {n-720} of 8760. Not a complete year.","",
            "| Mode | ENS (MWh) | Shortage hours | Peak hot spot (C) | Margin violations |",
            "|---|---:|---:|---:|---:|"]
    for r in s.itertuples():
        result.append(f"| {r.mode} | {r.ens:.6f} | {r.lole} | {r.hot:.6f} | {r.over_margin} |")
    result.extend(["","The checkpoint preserves state and source fingerprints; use resume.py for continuation.",
                   "The ranked references are complete, but these comparative metrics are only a prefix."])
    (OUT/"CHECKPOINT.md").write_text("\n".join(result)+"\n")
    new=[str(p.relative_to(ROOT)) for p in OUT.rglob("*") if p.is_file()
         and "__pycache__" not in p.parts and p.name!="files.sha256"]
    new+=["tests/test_gt229.py","tests/test_gt229_reporting.py"]
    if delta:
        new=[n for n in new if not ("/annual_full_" in n and n.endswith("_ranked.csv.gz"))]
    names=sorted(new if delta else old+new)
    assert len(names)==len(set(names))
    manifest=OUT/"files.sha256"
    manifest.write_text("".join(f"{sha((ROOT/n).read_bytes())}  {n}\n" for n in names))
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in sorted(names+[str(manifest.relative_to(ROOT))]):z.write(ROOT/n,n)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(z.read(n)==(ROOT/n).read_bytes() for n in z.namelist())
        print("PASS 669 baseline, 115 inherited overlay, total",len(z.namelist()))
    print(dest,dest.stat().st_size,sha(dest.read_bytes()))

if __name__=="__main__":
    import sys
    build(Path(sys.argv[1]).resolve(),delta="--delta" in sys.argv)
