"""Lossless GT230 restore following the 4368-hour base and GT229B, GT229C and GT229D supplements."""
from pathlib import Path
import sys,gzip,json,argparse
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"gt229d"))
from assemble_d import combine,read,digest,restore as restore_d
from resume import validated
from audit import case_inputs,experiment_inputs,SEED

def restore(seed=SEED):
    restore_d(seed)
    inp=case_inputs("annual","full",seed)
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(inp[3]),inp[-1])
    targets=[]
    for mode in ("adaptive","refined"):
        name=f"annual_full_{seed}_{mode}.csv.checkpoint.json.gz"
        target=OUT.parent/"gt229"/"checkpoints"/name
        base=validated(target,("annual","full",seed,mode),inp,sensor)
        patch=read(OUT/(mode+"_suffix.json.xz"))
        if patch["mode"]!=mode:raise ValueError("suffix mode mismatch")
        data=combine(base,patch)
        targets.append((target,data))
    for target,data in targets:
        tmp=target.with_suffix(".assemble_230.tmp")
        with gzip.open(tmp,"wt") as fp:
            json.dump(data,fp,allow_nan=False,separators=(",",":"))
        tmp.replace(target)
        print("assembled GT230",target,len(data["rows"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=SEED)
    restore(p.parse_args().seed)
