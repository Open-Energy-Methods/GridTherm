"""Create compact, hash-verified checkpoint continuation from the saved v1 archive."""
import gzip,lzma,json,zipfile,hashlib
from pathlib import Path
import sys
import pandas as pd
from assemble import digest,combine,read,OUT
ROOT=OUT.parents[1]
BASE=ROOT.parent/"GridTherm_GT229_checkpoint_delta.zip"

def build(dest):
    base_path="development/gt229/checkpoints/"
    for archive,root,count in (("GridTherm_v0.7.0-final.zip",ROOT.parent,669),
                               ("GridTherm_GT228_cumulative.zip",ROOT,115)):
        with zipfile.ZipFile(ROOT.parent/archive) as z:
            names=[n for n in z.namelist() if not n.endswith("/")]
            assert len(names)==count and all((root/n).read_bytes()==z.read(n) for n in names)
    print("verified all 669 baseline and 115 inherited GT-228 files")
    summary=pd.read_csv(ROOT/"development/gt229/summary.csv")
    resume=pd.read_csv(ROOT/"development/gt229/resume_validation.csv")
    n=int(summary.matched_hours.min())
    assert len(summary)==3 and summary.matched_hours.eq(n).all()
    with zipfile.ZipFile(BASE) as z:
        assert z.testzip() is None
        for mode in ("adaptive","refined"):
            name=f"annual_full_45900_{mode}.csv.checkpoint.json.gz"
            base=json.loads(gzip.decompress(z.read(base_path+name)))
            full=read(ROOT/base_path/name)
            k=len(base["rows"])
            assert k==4368 and len(full["rows"])>=n and len(full["rows"])>k
            assert len(full["rows"])==int(resume.loc[resume["mode"]==mode,"checkpoint_length"].iloc[0])
            assert base["fingerprint"]==full["fingerprint"]
            assert digest(base["rows"])==digest(full["rows"][:k])
            patch=dict(mode=mode,base_hours=k,end_hours=len(full["rows"]),
                       fingerprint=full["fingerprint"],base_rows_sha256=digest(base["rows"]),
                       combined_rows_sha256=digest(full["rows"]),rows=full["rows"][k:])
            reconstructed=combine(base,patch)
            assert reconstructed==full
            with open(OUT/(mode+"_suffix.json.xz"),"wb") as fp:
                fp.write(lzma.compress(json.dumps(patch,separators=(",",":"),allow_nan=False).encode(),preset=6))
    manifest=OUT/"base.json"
    manifest.write_text(json.dumps(dict(base_archive=BASE.name,base_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
                                      base_hours=4368,matched_hours=n,scored_hours=n-720),indent=2)+"\n")
    txt=["# GT-229B verified continuation","",
         f"Matched chronological hours: {n} of 9480 (720 warm-up).",
         f"Matched scored hours: {n-720} of 8760. Not a complete year.","",
         "| Mode | ENS (MWh) | Shortage hours | Peak hot spot (C) | Margin violations |",
         "|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        txt.append(f"| {row.mode} | {row.ens:.6f} | {row.lole} | {row.hot:.6f} | {row.over_margin} |")
    txt.extend(["","The annual comparison remains incomplete; do not extrapolate.",
                "Restore this supplement on top of the exact 4368-hour base using assemble.py."])
    (OUT/"CHECKPOINT.md").write_text("\n".join(txt)+"\n")
    # Keep prior source files untouched; audit outputs are copied here, not overlaid
    # onto the earlier recovery point.
    old=ROOT/"development/gt229"
    for name in ("summary.csv","month.csv","topology.csv","episode.csv","paired_hourly.csv.gz",
                 "paired_shortage_thresholds.csv","paired_episode.csv","transformer_outage_accounting.csv",
                 "charge_shedding.csv","resume_validation.csv","gate.json","tests.txt","integrity.txt"):
        (OUT/name).write_bytes((old/name).read_bytes())
    files=[p for p in OUT.iterdir() if p.is_file() and p.name not in ("files.sha256","telemetry_hourly.csv.gz")]
    files.append(ROOT/"tests/test_gt229b.py")
    m=OUT/"files.sha256"
    m.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in sorted(files)))
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files+[m]):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(z.read(str(p.relative_to(ROOT)))==p.read_bytes() for p in files+[m])
    print("verified exact suffix reconstruction and archive",dest,dest.stat().st_size)

if __name__=="__main__":
    build(Path(sys.argv[1]).resolve())
