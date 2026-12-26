"""Lossless qualification supplement; require complete and independently audited year."""
from pathlib import Path
import sys,json,gzip,lzma,zipfile,hashlib
import pandas as pd
from assemble_230 import OUT,combine,digest,read
ROOT=OUT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(dest):
    old=ROOT/"development/gt229"
    prior=["GridTherm_v0.7.0-final.zip","GridTherm_GT228_cumulative.zip",
           "GridTherm_GT229_checkpoint_delta.zip","GridTherm_GT229B_continuation.zip",
           "GridTherm_GT229C_continuation.zip","GridTherm_GT229D_continuation.zip"]
    paths=[ROOT.parent/n for n in prior]
    identities={p.name:sha(p) for p in paths}
    assert identities[prior[-1]]=="9493c757dcb4c36a3a95e22dee9b6e1c47239e93b19707f334f62fa6c63ed497"
    with zipfile.ZipFile(paths[-1]) as z:
        base=json.loads(z.read("development/gt229d/base.json"))
        for key,name in zip(("baseline","inherited","base","prior_supplement","second_supplement"),prior[:5]):
            assert identities[name]==base[key+"_sha256"]
    for path,root,count in ((paths[0],ROOT.parent,669),(paths[1],ROOT,115)):
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if not n.endswith("/")]
            assert len(names)==count and all((root/n).read_bytes()==z.read(n) for n in names)
    s=pd.read_csv(old/"summary.csv")
    resume=pd.read_csv(old/"resume_validation.csv")
    gate=json.loads((old/"gate.json").read_text())
    assert len(s)==3 and s.matched_hours.eq(9480).all() and s.complete_year.all()
    assert gate["primary_annual_comparison"]=="COMPLETE_SINGLE_PATH"
    assert gate["independent_replay"]=="PASS_PRIMARY_FULL_YEAR"
    assert resume.checkpoint_length.eq(9480).all() and resume.max_numeric_difference.lt(1e-8).all()
    assert "316 passed" in (old/"tests.txt").read_text()
    for mode in ("adaptive","refined"):
        name=f"annual_full_45900_{mode}.csv.checkpoint.json.gz"
        with zipfile.ZipFile(paths[2]) as z:
            base=json.loads(gzip.decompress(z.read("development/gt229/checkpoints/"+name)))
        for path,stage in zip(paths[3:],("gt229b","gt229c","gt229d")):
            with zipfile.ZipFile(path) as z:
                assert z.testzip() is None
                base=combine(base,json.loads(lzma.decompress(z.read(f"development/{stage}/{mode}_suffix.json.xz"))))
        full=read(old/"checkpoints"/name)
        k=len(base["rows"])
        assert k==8232 and len(full["rows"])==9480
        assert base["fingerprint"]==full["fingerprint"]
        assert digest(base["rows"])==digest(full["rows"][:k])
        patch=dict(mode=mode,base_hours=k,end_hours=9480,fingerprint=full["fingerprint"],
                   base_rows_sha256=digest(base["rows"]),combined_rows_sha256=digest(full["rows"]),rows=full["rows"][k:])
        assert combine(base,patch)==full
        (OUT/(mode+"_suffix.json.xz")).write_bytes(lzma.compress(json.dumps(patch,separators=(",",":"),allow_nan=False).encode(),preset=6))
    (OUT/"base.json").write_text(json.dumps(dict(required_archives=identities,base_hours=8232,matched_hours=9480,
                                                scored_hours=8760),indent=2)+"\n")
    for folder,names in ((old,("summary.csv","month.csv","topology.csv","episode.csv","paired_hourly.csv.gz",
                              "paired_shortage_thresholds.csv","paired_episode.csv","transformer_outage_accounting.csv",
                              "charge_shedding.csv","resume_validation.csv","gate.json","tests.txt","integrity.txt","ranked_panel.csv")),
                         (OUT.parent/"gt229b",("telemetry_summary.csv","thermal_exceedance_hours.csv","thermal_peak_context.csv")),
                         (OUT.parent/"gt229c",("risk_strata.csv","ranked_peak_matched_window.csv")),
                         (OUT.parent/"gt229d",("shortage_runs.csv","shortage_duration_summary.csv","rolling_window_peaks.csv",
                                               "input_coverage_monthly.csv","input_coverage_total.csv"))):
        for name in names:(OUT/name).write_bytes((folder/name).read_bytes())
    lines=["# GT-230: primary year complete","","Seed 45900; 720 warm-up + 8760 scored hours per controller.",
           "28,440 chronological controller-hour records independently replayed.","",
           "| Mode | ENS MWh | Shortage hours | Hot spot C | Margin violations |","|---|---:|---:|---:|---:|"]
    for r in s.itertuples():lines.append(f"| {r.mode} | {r.ens:.6f} | {r.lole} | {r.hot:.6f} | {r.over_margin} |")
    lines += ["","One synthetic stress path only. No population EENS or LOLE estimate; no candidate promotion.",
              "Multi-year paired panel remains outstanding. No GitHub writes or release version change."]
    (OUT/"FINDINGS.md").write_text("\n".join(lines)+"\n")
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!="files.sha256"]
    files.append(ROOT/"tests/test_gt230.py")
    manifest=OUT/"files.sha256"
    manifest.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in sorted(files)))
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files+[manifest]):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and all(z.read(str(p.relative_to(ROOT)))==p.read_bytes() for p in files+[manifest])
    print("verified exact A+B+C+D+GT230 reconstruction",len(files),dest,dest.stat().st_size)
if __name__=="__main__":build(Path(sys.argv[1]).resolve())
