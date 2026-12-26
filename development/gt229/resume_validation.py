"""Re-solve final 12 hours from a serialized real annual checkpoint prefix."""
from pathlib import Path
import pandas as pd
import argparse
from audit import case_inputs,SEED,OUT,experiment_inputs
from resume import validated
from gridtherm.cigre_gt228 import replay_mpc

def validate(seed=SEED,source="cache"):
    inputs=case_inputs("annual","full",seed)
    d,g,t,a,c,warm=inputs
    sensor=experiment_inputs(seed,"stress" if seed%2==0 else "sampled",len(a),warm)
    records=[]
    for mode in ("adaptive","refined"):
        job=("annual","full",seed,mode)
        base=OUT/"checkpoints" if source=="saved" else Path("cache228")
        checkpoint=base/f"annual_full_{seed}_{mode}.csv.checkpoint.json.gz"
        saved=validated(checkpoint,job,inputs,sensor)["rows"]
        n=len(saved)
        assert n>=12
        # The two extra hours retain the original three-hour forecast through
        # the final compared hour. They are NOT compared or exported.
        stop=min(len(a),n+2)
        again=replay_mpc(d[:stop],g[:stop],t[:stop],a[:stop],sensor,
                         mode,warm=warm,prefix=saved[:n-12])
        maxdiff=0.
        for old,new in zip(saved[n-12:n],again[n-12:n]):
            for key,x in old.items():
                if key=="seconds":continue
                y=new[key]
                if isinstance(x,(int,float)) and not isinstance(x,bool):
                    maxdiff=max(maxdiff,abs(x-y))
                else:
                    assert x==y
        assert maxdiff<1e-8, maxdiff
        records.append(dict(seed=seed,mode=mode,checkpoint_length=n,
                            compared_hours=12,max_numeric_difference=maxdiff))
    pd.DataFrame(records).to_csv(OUT/"resume_validation.csv",index=False)
    print(pd.DataFrame(records).to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=["cache","saved"],default="cache")
    p.add_argument("--seed",type=int,default=SEED)
    a=p.parse_args()
    validate(a.seed,a.source)
