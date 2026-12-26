"""One independently audited annual ranked reference; not comparative qualification."""
from pathlib import Path
import pandas as pd
import sys
from run import study
from report import verify

OUT=Path(__file__).parent
SEED=45900

if __name__=="__main__":
    Path("cache228").mkdir(exist_ok=True)
    job=("annual","full",SEED,"ranked")
    audit_only = "--audit-only" in sys.argv
    path = OUT/"annual_ranked_45900.csv.gz" if audit_only else study(job)
    f=pd.read_csv(path,dtype={"event":str})
    r=verify(f,*job)
    if not audit_only:
        f.to_csv(OUT/"annual_ranked_45900.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    pd.DataFrame([r]).to_csv(OUT/"annual_ranked_45900_summary.csv",index=False)
    print("verified",len(f),"hours",r)
