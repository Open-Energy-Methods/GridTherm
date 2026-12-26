import numpy as np
import pytest
from gridtherm.cigre_gt227 import inputs, upper_initial, Rating, certify
from gridtherm.cigre_gt228 import decide, replay_mpc, make_plan
from gridtherm.cigre_der import Policy
from gridtherm.thermal_gt226 import experiment_inputs


def test_candidate_exclusivity_and_certification():
    d,g,t,a=inputs("hot","none",hours=12)[:4]
    state=upper_initial(a[0])
    rating=Rating(reserve=0.75)
    for soc in (np.zeros(2),np.full(2,2.95)):
        p,c,tag=decide(d[:3],g[:3],t[:3],a[:3],state,soc,0,rating)
        assert not np.any((p["ch"]>1e-7)&(p["dis"]>1e-7))
        certify(p,t[:len(c)],a[:len(c)],state,soc,rating)
        assert max(x[2] for x in c)<109


def test_repair_mask_blocks_opposite_mode():
    d,g,t,a=inputs("hot","none",hours=8)[:4]
    mask=np.array([[1,-1],[-1,1],[1,1]])
    p=make_plan(d[:3],g[:3],t[:3],a[:3],upper_initial(a[0]),
                np.ones(2),np.zeros(2),0,Policy("test",shift=False),
                radius=.16,power=1,energy=3,inverter=1.2,reserve=.75,
                storage_mask=mask)
    assert np.all(p["ch"][mask==-1]<1e-7)
    assert np.all(p["dis"][mask==1]<1e-7)


def test_causal_adaptive_replay_and_bounds():
    d,g,t,a=inputs("hot","none",hours=8)[:4]
    sensor=experiment_inputs(45800,"stress",len(a),0)
    rows=replay_mpc(d,g,t,a,sensor,"adaptive",warm=0)
    assert max(r["post_under"] for r in rows)<1e-7
    assert max(r["hot"] for r in rows)<109
    d[4:]*=1.15
    a[4:]+=1
    other=replay_mpc(d,g,t,a,sensor,"adaptive",warm=0)
    for x,y in zip(rows[:4],other[:4]):
        for key in ("ens","soc","charge","discharge","hot"):
            assert x[key]==pytest.approx(y[key],abs=1e-9)


def test_invalid_relaxed_proposal_never_executes(monkeypatch):
    from gridtherm import cigre_gt228 as m
    d,g,t,a=inputs("hot","none",hours=4)[:4]
    original=m.make_plan
    calls=[]
    def inject(*args, **kw):
        p=original(*args, **kw)
        calls.append(kw.get("storage_mask"))
        if len(calls)==1:
            # Deliberately corrupt relaxed proposal. Only the re-solved
            # plan may be returned/certified.
            p["ch"][0,0]=0.5
            p["dis"][0,0]=0.3
        return p
    monkeypatch.setattr(m,"make_plan",inject)
    p,c,repaired=m.certified_plan(d[:3],g[:3],t[:3],a[:3],upper_initial(a[0]),
                                  np.zeros(2),0,Rating(reserve=.75),1.0,
                                  None,None,.16)
    assert repaired and len(calls)==2 and calls[1][0,0]==1
    assert np.all(p["ch"]*p["dis"]<1e-7)
    assert len(c)==3


def test_resume_matches_continuous_replay():
    d,g,t,a=inputs("hot","none",hours=12)[:4]
    sensor=experiment_inputs(45800,"stress",len(a),0)
    full=replay_mpc(d,g,t,a,sensor,"adaptive",warm=0)
    continued=replay_mpc(d,g,t,a,sensor,"adaptive",warm=0,prefix=full[:5])
    for x,y in zip(full,continued):
        assert {k:v for k,v in x.items() if k!="seconds"} == {k:v for k,v in y.items() if k!="seconds"}
