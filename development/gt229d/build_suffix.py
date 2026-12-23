"""Create compact D suffix and verify exact four-part reconstruction."""
from pathlib import Path
import sys,json,gzip,lzma,zipfile,hashlib
import pandas as pd
from assemble_d import OUT,combine,digest,read
from scenario_coverage import analyze as coverage_analysis
ROOT=OUT.parents[1]
A=ROOT.parent/"GridTherm_GT229_checkpoint_delta.zip"
B=ROOT.parent/"GridTherm_GT229B_continuation.zip"
C=ROOT.parent/"GridTherm_GT229C_continuation.zip"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(dest):
    coverage_analysis()
    for arc,root,count in (("GridTherm_v0.7.0-final.zip",ROOT.parent,669),
                           ("GridTherm_GT228_cumulative.zip",ROOT,115)):
        with zipfile.ZipFile(ROOT.parent/arc) as z:
            names=[n for n in z.namelist() if not n.endswith("/")]
            assert len(names)==count and all((root/n).read_bytes()==z.read(n) for n in names)
    old=ROOT/"development/gt229"
    summary=pd.read_csv(old/"summary.csv")
    resume=pd.read_csv(old/"resume_validation.csv")
    n=int(summary.matched_hours.min())
    assert len(summary)==3 and summary.matched_hours.eq(n).all()
    gate=json.loads((old/"gate.json").read_text())
    assert gate["completed_matched_chronological_hours"]==n
    assert gate["independent_replay"].startswith("PASS")
    assert resume.max_numeric_difference.lt(1e-8).all()
    assert "314 passed" in (old/"tests.txt").read_text()
    with zipfile.ZipFile(A) as za,zipfile.ZipFile(B) as zb,zipfile.ZipFile(C) as zc:
        assert za.testzip() is None and zb.testzip() is None and zc.testzip() is None
        c_manifest=json.loads(zc.read("development/gt229c/base.json"))
        assert c_manifest["base_sha256"]==sha(A)
        assert c_manifest["prior_supplement_sha256"]==sha(B)
        assert c_manifest["matched_hours"]==6888
        assert sha(C)=="3ca6c22718777f68017b0e55a53ce45a8758ba82f46203915808953bf1468b2c"
        for mode in ("adaptive","refined"):
            name=f"annual_full_45900_{mode}.csv.checkpoint.json.gz"
            base=json.loads(gzip.decompress(za.read("development/gt229/checkpoints/"+name)))
            b=json.loads(lzma.decompress(zb.read("development/gt229b/"+mode+"_suffix.json.xz")))
            base=combine(base,b)
            c=json.loads(lzma.decompress(zc.read("development/gt229c/"+mode+"_suffix.json.xz")))
            base=combine(base,c)
            full=read(old/"checkpoints"/name)
            k=len(base["rows"])
            assert k==6888 and len(full["rows"])>=n and len(full["rows"])>k
            assert len(full["rows"])==int(resume.loc[resume["mode"]==mode,"checkpoint_length"].iloc[0])
            assert base["fingerprint"]==full["fingerprint"]
            assert digest(base["rows"])==digest(full["rows"][:k])
            p=dict(mode=mode,base_hours=k,end_hours=len(full["rows"]),fingerprint=full["fingerprint"],
                   base_rows_sha256=digest(base["rows"]),combined_rows_sha256=digest(full["rows"]),rows=full["rows"][k:])
            assert combine(base,p)==full
            (OUT/(mode+"_suffix.json.xz")).write_bytes(lzma.compress(json.dumps(p,separators=(",",":"),allow_nan=False).encode(),preset=6))
    (OUT/"base.json").write_text(json.dumps(dict(baseline_archive="GridTherm_v0.7.0-final.zip",
                baseline_sha256=sha(ROOT.parent/"GridTherm_v0.7.0-final.zip"),
                inherited_archive="GridTherm_GT228_cumulative.zip",
                inherited_sha256=sha(ROOT.parent/"GridTherm_GT228_cumulative.zip"),
                base_archive=A.name,base_sha256=sha(A),
                prior_supplement=B.name,prior_supplement_sha256=sha(B),second_supplement=C.name,second_supplement_sha256=sha(C),base_hours=6888,matched_hours=n,
                scored_hours=n-720),indent=2)+"\n")
    lines=["# GT-229D verified continuation","",f"Matched chronological hours: {n} of 9480 (720 warm-up).",
           f"Matched scored hours: {n-720} of 8760. " + ("Complete primary path." if n==9480 else "Not a complete year.") + "","",
           "| Mode | ENS (MWh) | Shortage hours | Peak hot spot (C) | Margin violations |",
           "|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {row.mode} | {row.ens:.6f} | {row.lole} | {row.hot:.6f} | {row.over_margin} |")
    lines.extend(["","Primary path completion is not multi-year qualification; no extrapolation.",
                  "Restore the A+B+C+D chain using assemble_d.py."])
    (OUT/"CHECKPOINT.md").write_text("\n".join(lines)+"\n")
    for name in ("summary.csv","month.csv","topology.csv","episode.csv","paired_hourly.csv.gz",
                 "paired_shortage_thresholds.csv","paired_episode.csv","transformer_outage_accounting.csv",
                 "charge_shedding.csv","resume_validation.csv","gate.json","tests.txt","integrity.txt"):
        (OUT/name).write_bytes((old/name).read_bytes())
    for name in ("telemetry_summary.csv","thermal_exceedance_hours.csv","thermal_peak_context.csv"):
        (OUT/name).write_bytes((OUT.parent/"gt229b"/name).read_bytes())
    for name in ("risk_strata.csv","ranked_peak_matched_window.csv"):
        (OUT/name).write_bytes((OUT.parent/"gt229c"/name).read_bytes())
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!="files.sha256"]
    files.append(ROOT/"tests/test_gt229d.py")
    manifest=OUT/"files.sha256"
    manifest.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in sorted(files)))
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files+[manifest]):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(z.read(str(p.relative_to(ROOT)))==p.read_bytes() for p in files+[manifest])
    print("verified 669 baseline, 115 inherited GT-228 files, exact A+B+C+D reconstruction",dest,dest.stat().st_size)

if __name__=="__main__":
    build(Path(sys.argv[1]).resolve())
