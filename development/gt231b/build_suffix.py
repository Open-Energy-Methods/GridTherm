"""Pack only new chronological records using a bit-exact deduplicated column codec."""
from pathlib import Path
import sys,json,gzip,lzma,zipfile,hashlib
import pandas as pd
from restore_b import OUT,A,digest,reconstruct
from codec import encode,decode
from interval import analyze as interval_analysis
ROOT=OUT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(dest):
    archive=ROOT.parent/"GridTherm_GT231A_panel_checkpoint.zip"
    assert sha(archive)=="88bfe9e945f3ca3283be2ca737ba67d0a7818609d125dc3b47576fd66e1a326f"
    for arc,root,count in (("GridTherm_v0.7.0-final.zip",ROOT.parent,669),
                           ("GridTherm_GT228_cumulative.zip",ROOT,115)):
        with zipfile.ZipFile(ROOT.parent/arc) as z:
            names=[n for n in z.namelist() if not n.endswith("/")]
            assert len(names)==count and all((root/n).read_bytes()==z.read(n) for n in names)
    s=pd.read_csv(A/"panel_summary.csv");gate=json.loads((A/"gate.json").read_text())
    assert len(s)==12 and gate["completed_paths"]>=1
    assert "324 passed" in (OUT/"tests.txt").read_text()
    interval_analysis(archive)
    records=[];groups=[];fulls=[];bases=[]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for seed in (45901,45902,45903):
            n=int(s[s.seed==seed].matched_hours.min())
            assert n==gate["seed_chronological_hours"][str(seed)] and n>1008
            rv=pd.read_csv(A/str(seed)/"resume_validation.csv")
            assert len(rv)==2 and rv.max_numeric_difference.lt(1e-8).all()
            for mode in ("adaptive","refined"):
                base=json.loads(lzma.decompress(z.read(f"development/gt231/{seed}_{mode}.json.xz")))
                name=f"annual_full_{seed}_{mode}.csv.checkpoint.json.gz"
                with gzip.open(A/"checkpoints"/name,"rt") as fp:full=json.load(fp)
                k=len(base["rows"]);end=len(full["rows"])
                assert k==1008 and end==int(rv[rv["mode"]==mode].checkpoint_length.iloc[0])>=n
                assert base["fingerprint"]==full["fingerprint"]
                assert digest(base["rows"])==digest(full["rows"][:k])
                r=dict(seed=seed,mode=mode,base_hours=k,end_hours=end,base_digest=digest(base["rows"]),full_digest=digest(full["rows"]))
                tail=dict(fingerprint=full["fingerprint"],rows=full["rows"][k:])
                records.append(r);groups.append(tail);fulls.append(full);bases.append(base)
    payload=encode(groups);decoded=decode(payload)
    assert all(reconstruct(b,t,r)==f for b,t,r,f in zip(bases,decoded,records,fulls))
    (OUT/"suffix.bin.xz").write_bytes(payload)
    (OUT/"index.json").write_text(json.dumps(dict(base_archive=archive.name,base_sha256=sha(archive),records=records),indent=2)+"\n")
    for name in ("panel_summary.csv","paired_seed_differences.csv","input_coverage.csv","gate.json"):
        (OUT/name).write_bytes((A/name).read_bytes())
    for seed in (45901,45902,45903):
        target=OUT/str(seed);target.mkdir(exist_ok=True)
        for f in (A/str(seed)).glob("*.csv*"):(target/f.name).write_bytes(f.read_bytes())
    files=[p for p in OUT.iterdir() if p.is_file() and p.name!="files.sha256"]
    for seed in (45901,45902,45903):files+=sorted((OUT/str(seed)).glob("*.csv*"))
    files.append(ROOT/"tests/test_gt231b.py")
    manifest=OUT/"files.sha256";manifest.write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in sorted(files)))
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files+[manifest]):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and all(z.read(str(p.relative_to(ROOT)))==p.read_bytes() for p in files+[manifest])
    print("verified exact six reconstructed paths",len(files),dest,dest.stat().st_size,"payload",len(payload))
if __name__=="__main__":build(Path(sys.argv[1]).resolve())
