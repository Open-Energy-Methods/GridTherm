"""Machine-readable primary annual gate; never infer annual results from a prefix."""
from pathlib import Path
import json
import pandas as pd
OUT=Path(__file__).resolve().parent

def gate():
    s=pd.read_csv(OUT/"summary.csv")
    assert set(s["mode"])=={"ranked","refined","adaptive"} and len(s)==3
    assert s.seed.nunique()==1
    n=int(s.matched_hours.min())
    assert s.matched_hours.eq(n).all() and s.hours.eq(n-720).all()
    assert s.complete_year.eq(n==9480).all()
    assert s.over_margin.eq(0).all()
    assert (s.pre_under<1e-7).all() and (s.post_under<1e-7).all()
    ranked=pd.read_csv(OUT/"ranked_panel.csv")
    assert ranked.seed.tolist()==[45900,45901,45902,45903]
    assert ranked.hours.eq(8760).all()
    status=dict(primary_seed=int(s.seed.iloc[0]),required_chronological_hours=9480,
                completed_matched_chronological_hours=n,scored_hours=n-720,
                remaining_scored_hours=9480-n,
                independent_replay="PASS_FOR_MATCHED_PREFIX" if n<9480 else "PASS_PRIMARY_FULL_YEAR",
                primary_annual_comparison="INCOMPLETE" if n<9480 else "COMPLETE_SINGLE_PATH",
                ranked_reference_panel="PASS_REPLAY_4_PATHS",
                multi_year_paired_qualification="NOT_ESTABLISHED",
                candidate_promotion="NOT_AUTHORIZED_BY_EVIDENCE",
                v090_release="NOT_READY")
    (OUT/"gate.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status,indent=2))
    return status
if __name__=="__main__":
    gate()
