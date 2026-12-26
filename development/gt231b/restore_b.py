"""Reconstruct B from the A payloads and exact lossless B suffix."""
from pathlib import Path
import sys,gzip,json,lzma
OUT=Path(__file__).resolve().parent
A=OUT.parent/"gt231"
sys.path.insert(0,str(A))
sys.path.insert(0,str(OUT))
from codec import digest,decode
from restore_panel import select,validated,case_inputs,experiment_inputs

def reconstruct(base,tail,record):
    if base["fingerprint"]!=tail["fingerprint"]:raise ValueError("fingerprint mismatch")
    if len(base["rows"])!=record["base_hours"] or digest(base["rows"])!=record["base_digest"]:
        raise ValueError("base checkpoint mismatch")
    rows=base["rows"]+tail["rows"]
    if len(rows)!=record["end_hours"] or digest(rows)!=record["full_digest"]:
        raise ValueError("combined digest mismatch")
    if any(r["h"]!=i or r["mode"]!=record["mode"] for i,r in enumerate(rows)):
        raise ValueError("chronology mismatch")
    return dict(fingerprint=base["fingerprint"],rows=rows)

def restore():
    manifest=json.loads((OUT/"index.json").read_text())
    suffix=decode((OUT/"suffix.bin.xz").read_bytes())
    if len(suffix)!=len(manifest["records"]):raise ValueError("missing suffix")
    plans=[]
    for r,tail in zip(manifest["records"],suffix):
        seed,mode=r["seed"],r["mode"]
        base=json.loads(lzma.decompress((A/f"{seed}_{mode}.json.xz").read_bytes()))
        full=reconstruct(base,tail,r)
        inp=case_inputs("annual","full",seed)
        sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(inp[3]),inp[-1])
        name=f"annual_full_{seed}_{mode}.csv.checkpoint.json.gz"
        saved=A/"checkpoints";saved.mkdir(exist_ok=True)
        cache=Path("cache228");cache.mkdir(exist_ok=True)
        tmp=saved/(name+".tmp")
        with gzip.open(tmp,"wt") as f:json.dump(full,f,separators=(",",":"),allow_nan=False)
        validated(tmp,("annual","full",seed,mode),inp,sensor);tmp.unlink()
        for path in (saved/name,cache/name):
            old=validated(path,("annual","full",seed,mode),inp,sensor) if path.exists() else None
            plans.append((path,select(old,full)))
    for path,data in plans:
        tmp=path.with_suffix(".restore.tmp")
        with gzip.open(tmp,"wt") as f:json.dump(data,f,separators=(",",":"),allow_nan=False)
        tmp.replace(path)
        print("restored",path,len(data["rows"]))

if __name__=="__main__":restore()
