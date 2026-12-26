"""Independent physical and restart audit of regenerated trajectories."""
from pathlib import Path
import sys,json,shutil
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;DEV=OUT.parent
sys.path[:0]=[str(DEV/'gt229'),str(DEV/'gt228')]
import audit,resume_validation,paired_analysis
sys.path[:0]=[str(DEV/'gt231d'),str(DEV/'gt231c')]
from strata import masks_for,summarize
from tradeoff import compare as tradeoff
from thermal_exposure import summarize as thermal_exposure
from recover import SEEDS,MODES,name

def contingency_episodes(frame,masks,seed,scope,offset=0):
    """Paired ENS on contiguous exogenous outage episodes, with censoring flags."""
    n=len(frame); assert n and np.array_equal(frame.h,np.arange(offset,offset+n))
    rows=[]
    for stratum in ('transformer_outage','line_only_outage'):
        mask=masks[stratum]
        edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8)))
        for start,end in zip(edges[::2],edges[1::2]):
            a,b=max(start,offset),min(end,offset+n)
            if a>=b:continue
            v=frame.iloc[a-offset:b-offset]
            ens={m:float(v[m].sum()) for m in ('ranked','refined','adaptive')}
            rows.append(dict(seed=seed,scope=scope,stratum=stratum,episode_start=int(start),
                observed_start=int(a),observed_end_exclusive=int(b),observed_hours=int(b-a),
                left_censored=bool(a>start or start==0),right_censored=bool(b<end or end==len(mask)),
                **{f'{m}_ENS_MWh':e for m,e in ens.items()},
                **{f'{m}_shortage_hours':int((v[m]>1e-6).sum()) for m in ens},
                refined_delta_MWh=ens['refined']-ens['ranked'],adaptive_delta_MWh=ens['adaptive']-ens['ranked']))
        selected=[x for x in rows if x['stratum']==stratum]
        assert sum(x['observed_hours'] for x in selected)==int(mask[offset:offset+n].sum())
        for m in ('ranked','refined','adaptive'):
            y=frame[m].to_numpy()[mask[offset:offset+n]]
            np.testing.assert_allclose(sum(x[f'{m}_ENS_MWh'] for x in selected),y.sum(),rtol=0,atol=1e-8)
            assert sum(x[f'{m}_shortage_hours'] for x in selected)==int((y>1e-6).sum())
    return rows

def peak_demand_tradeoff(frame,masks,seed,scope,offset=0):
    """Paired high-demand outcomes at multiple shortage thresholds."""
    n=len(frame); assert n and np.array_equal(frame.h,np.arange(offset,offset+n))
    selected=frame.iloc[np.flatnonzero(masks['demand_top_decile'][offset:offset+n])]
    rows=[]
    for threshold in (1e-6,0.01,0.1,1.0):
        for mode,reference in (('refined','ranked'),('adaptive','ranked'),('adaptive','refined')):
            a=selected[mode].to_numpy(); b=selected[reference].to_numpy(); x=a>threshold;y=b>threshold
            assert np.isfinite(a).all() and np.isfinite(b).all()
            both=int((x&y).sum());only=int((x&~y).sum());ref_only=int((~x&y).sum());neither=int((~x&~y).sum())
            assert both+only+ref_only+neither==len(selected)
            rows.append(dict(seed=seed,scope=scope,mode=mode,reference=reference,threshold_MWh=threshold,
                observed_hours=len(selected),both_shortage=both,mode_only_shortage=only,reference_only_shortage=ref_only,neither_shortage=neither,
                mode_ENS_MWh=float(a.sum()),reference_ENS_MWh=float(b.sum()),ENS_delta_MWh=float((a-b).sum()),shortage_hours_delta=only-ref_only))
    return rows

def run(target):
    report=OUT/f'audit_{target}';report.mkdir(exist_ok=True)
    frames=[pd.read_csv(DEV/'gt230'/'summary.csv')];comp=[];strata=[];trade=[];coverage=[];thermal=[];contingencies=[];demand_trade=[]
    for seed in SEEDS:
        seedout=report/str(seed);seedout.mkdir(exist_ok=True)
        # Audit source must be a development child, since the frozen audit's
        # fingerprint looks up OUT.parent / gt228. Temporary outputs stay here.
        audit.OUT=OUT;resume_validation.OUT=OUT;paired_analysis.OUT=seedout
        (OUT/'checkpoints').mkdir(exist_ok=True)
        for mode in MODES:shutil.copyfile(OUT/f'snapshot_{target}'/name(seed,mode),OUT/'checkpoints'/name(seed,mode))
        shutil.copyfile(Path('cache228')/f'annual_full_{seed}_ranked.csv.gz',OUT/f'annual_full_{seed}_ranked.csv.gz')
        data=audit.audit(seed=seed,source='saved',allow_prefix=(target!=9480));resume_validation.validate(seed=seed,source='saved')
        for f in ('summary.csv','month.csv','topology.csv','episode.csv','paired_hourly.csv.gz','resume_validation.csv'):shutil.move(OUT/f,seedout/f)
        paired_analysis.analyze();frames.append(data)
        new=pd.read_csv(seedout/'paired_hourly.csv.gz');masks=masks_for(seed);previous=8352 if target==9480 else max(0,len(new)-1008)
        thermal.extend(thermal_exposure(seed,target,masks,previous))
        demand_trade.extend(peak_demand_tradeoff(new,masks,seed,'cumulative'))
        if previous:demand_trade.extend(peak_demand_tradeoff(new.iloc[previous:],masks,seed,'new_interval',previous))
        contingencies.extend(contingency_episodes(new,masks,seed,'cumulative'))
        if previous:contingencies.extend(contingency_episodes(new.iloc[previous:],masks,seed,'new_interval',previous))
        strata.extend(summarize(new,masks,seed,'cumulative'));trade.extend(tradeoff(new,seed,'cumulative'))
        if previous:
            strata.extend(summarize(new.iloc[previous:],masks,seed,'new_interval',previous));trade.extend(tradeoff(new.iloc[previous:],seed,'new_interval',previous))
        for k,v in masks.items():coverage.append(dict(seed=seed,stratum=k,full_year_hours=int(v.sum()),observed_hours=int(v[:len(new)].sum()),remaining_hours=int(v[len(new):].sum())))
        for stage, source in [('b',DEV/'gt231b'),('c',DEV/'gt231c'),('d',DEV/'gt231d')]+[(stage,OUT/f'audit_{hours}') for stage,hours in [('e',5040),('f',6048),('g',7056),('h',8064),('i',9072)] if target>hours]:
            old=pd.read_csv(source/str(seed)/'paired_hourly.csv.gz');n=min(len(old),len(new));assert np.array_equal(old.h[:n],new.h[:n])
            for mode in ('ranked','refined','adaptive'):
                x=old[mode].iloc[:n].to_numpy();y=new[mode].iloc[:n].to_numpy();err=float(np.max(abs(x-y)));assert err<1e-8,(seed,stage,mode,err)
                comp.append(dict(seed=seed,archive_stage=stage,mode=mode,compared_hours=n,max_hourly_ENS_difference=err))
    if target==9480:
        # Re-audit the immutable primary GT230 trajectory independently, too.
        primary=report/'45900';primary.mkdir(exist_ok=True)
        for mode in MODES:
            shutil.copyfile(DEV/'gt229'/'checkpoints'/name(45900,mode),OUT/'checkpoints'/name(45900,mode))
        audit.OUT=OUT;resume_validation.OUT=OUT;paired_analysis.OUT=primary
        fresh=audit.audit(seed=45900,source='saved',allow_prefix=False);resume_validation.validate(seed=45900,source='saved')
        for f in ('summary.csv','month.csv','topology.csv','episode.csv','paired_hourly.csv.gz','resume_validation.csv'):shutil.move(OUT/f,primary/f)
        old=pd.read_csv(DEV/'gt230'/'paired_hourly.csv.gz');new=pd.read_csv(primary/'paired_hourly.csv.gz')
        assert len(old)==len(new)==8760 and np.array_equal(old.h,new.h)
        for mode in ('ranked','refined','adaptive'):
            err=float(np.max(abs(old[mode]-new[mode])));assert err<1e-8
            comp.append(dict(seed=45900,archive_stage='gt230',mode=mode,compared_hours=len(old),max_hourly_ENS_difference=err))
        a=frames[0].sort_values('mode');b=fresh.sort_values('mode');assert np.array_equal(a['mode'],b['mode'])
        for col in ('ens','all_ens','lole','hot','oil','over','over_margin','start_soc','end_soc','discharge'):
            np.testing.assert_allclose(a[col],b[col],rtol=0,atol=1e-7)
        frames[0]=fresh;paired_analysis.analyze()
    pd.concat(frames,ignore_index=True).to_csv(report/'panel_summary.csv',index=False)
    pd.DataFrame(comp).to_csv(report/'historical_comparison.csv',index=False)
    pd.DataFrame(thermal).to_csv(report/'thermal_exposure.csv',index=False)
    pd.DataFrame(strata).to_csv(report/'stratified_reliability.csv',index=False);pd.DataFrame(trade).to_csv(report/'policy_tradeoff.csv',index=False);pd.DataFrame(coverage).to_csv(report/'input_coverage.csv',index=False)
    scored=target-720;gate=dict(chronological_hours=target,scored_hours_per_new_seed=scored,total_scored_scenario_hours=8760+3*scored,panel_coverage=(8760+3*scored)/35040,completed_paths=4 if target==9480 else 1,annual_panel='COMPLETE_SYNTHETIC_4_SEED' if target==9480 else 'INCOMPLETE',candidate_promotion='NOT_AUTHORIZED',release='NOT_READY')
    (report/'gate.json').write_text(json.dumps(gate,indent=2)+'\n')
    # Record scope and descriptive qualification results separately from the release gate.
    panel=pd.concat(frames,ignore_index=True); t=pd.DataFrame(thermal); cov=pd.DataFrame(coverage)
    restarts=pd.concat([pd.read_csv(report/str(seed)/'resume_validation.csv') for seed in ((45900,)+SEEDS if target==9480 else SEEDS)],ignore_index=True)
    assert len(panel)==12 and len(restarts)==(8 if target==9480 else 6) and (restarts.checkpoint_length==target).all()
    if target==9480:
        assert panel.complete_year.all() and panel.hours.eq(8760).all() and panel.matched_hours.eq(9480).all() and cov.remaining_hours.eq(0).all()
    assert (panel[['over','over_margin']]==0).all().all()
    assert (t[['thermal_limit_violations','margin_violations']]==0).all().all()
    assert (cov.observed_hours+cov.remaining_hours==cov.full_year_hours).all()
    h=cov[cov.stratum=='ambient_top_decile']; block=t[(t.scope=='new_interval') & (t.stratum=='all_hours')]
    qualification=dict(scored_scenario_hours=gate['total_scored_scenario_hours'],panel_coverage=gate['panel_coverage'],
        completed_years=4 if target==9480 else 1,partial_years=0 if target==9480 else len(SEEDS),matched_policy_seed_rows=len(panel),
        thermal_violations=int(panel.over.sum()),margin_violations=int(panel.over_margin.sum()),
        historical_ENS_comparison_groups=len(comp),historical_max_hourly_ENS_difference_MWh=max(x['max_hourly_ENS_difference'] for x in comp),
        restart_trajectories=len(restarts),restart_hours_per_trajectory=12,restart_max_numeric_difference=float(restarts.max_numeric_difference.max()),
        hottest_decile_observed_hours=int(h.observed_hours.sum()),hottest_decile_full_year_hours=int(h.full_year_hours.sum()),
        incremental_peak_actual_hot_C=float(block.max_actual_hot_C.max()),incremental_peak_actual_oil_C=float(block.max_actual_oil_C.max()),
        limitation='Four complete synthetic years, descriptive matched panel; no population inference, promotion or field qualification.' if target==9480 else 'Synthetic matched prefixes; incomplete annual panel, descriptive only; no promotion or field qualification.')
    (report/'qualification.json').write_text(json.dumps(qualification,indent=2)+'\n')
    # Aggregate only the three matched additional seeds; strata can overlap.
    # No independence assumption or extrapolation from these observed hours.
    exposure=cov.groupby('stratum',as_index=False)[['full_year_hours','observed_hours','remaining_hours']].sum()
    exposure['coverage_fraction']=exposure.observed_hours/exposure.full_year_hours
    exposure['scope']='three_additional_seeds'
    exposure.to_csv(report/'panel_exposure.csv',index=False)
    reliability=pd.DataFrame(strata).groupby(['scope','stratum','mode'],as_index=False).agg(
        observed_hours=('observed_stratum_hours','sum'),ENS_MWh=('ENS_MWh','sum'),
        shortage_hours=('shortage_hours','sum'),peak_hourly_ENS_MWh=('peak_hourly_ENS_MWh','max'))
    reliability['ENS_per_exposed_hour_MWh']=reliability.ENS_MWh/reliability.observed_hours.replace(0,np.nan)
    reliability['shortage_fraction']=reliability.shortage_hours/reliability.observed_hours.replace(0,np.nan)
    thermal_panel=t.groupby(['scope','stratum','mode'],as_index=False).agg(
        thermal_observed_hours=('observed_hours','sum'),max_actual_hot_C=('max_actual_hot_C','max'),
        max_actual_oil_C=('max_actual_oil_C','max'),minimum_hot_margin_K=('minimum_hot_margin_K','min'),
        minimum_oil_margin_K=('minimum_oil_margin_K','min'),thermal_limit_violations=('thermal_limit_violations','sum'),
        margin_violations=('margin_violations','sum'))
    result=reliability.merge(thermal_panel,on=['scope','stratum','mode'],validate='one_to_one')
    assert (result.observed_hours==result.thermal_observed_hours).all()
    assert len(result)==36
    result.drop(columns='thermal_observed_hours').to_csv(report/'panel_stratified_outcomes.csv',index=False)
    pd.DataFrame(contingencies).to_csv(report/'contingency_episodes.csv',index=False)
    pd.DataFrame(demand_trade).to_csv(report/'peak_demand_tradeoff.csv',index=False)
    if target==9480:
        p=panel.copy(); ref=p[p['mode']=='ranked'].set_index('seed')
        p['ENS_delta_vs_ranked_MWh']=p.ens-p.seed.map(ref.ens)
        p['ENS_reduction_pct']=100*(1-p.ens/p.seed.map(ref.ens))
        p['shortage_delta_vs_ranked_hours']=p.lole-p.seed.map(ref.lole)
        p[['seed','mode','hours','ens','lole','hot','oil','ENS_delta_vs_ranked_MWh','ENS_reduction_pct','shortage_delta_vs_ranked_hours','discharge','ens_boundary_credit_sensitivity']].to_csv(report/'annual_seed_comparison.csv',index=False)
        a=p.groupby('mode',as_index=False).agg(scored_scenario_hours=('hours','sum'),ENS_MWh=('ens','sum'),shortage_hours=('lole','sum'),peak_hot_C=('hot','max'),peak_oil_C=('oil','max'),min_seed_ENS_reduction_pct=('ENS_reduction_pct','min'),max_seed_ENS_reduction_pct=('ENS_reduction_pct','max'),battery_discharge_MWh=('discharge','sum'),boundary_credit_sensitivity_MWh=('ens_boundary_credit_sensitivity','sum'))
        a['ENS_reduction_vs_ranked_pct']=100*(1-a.ENS_MWh/float(a.loc[a['mode']=='ranked','ENS_MWh'].iloc[0]))
        assert a.scored_scenario_hours.eq(35040).all()
        a.to_csv(report/'annual_controller_comparison.csv',index=False)
    print('historical comparison max',max(x['max_hourly_ENS_difference'] for x in comp),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
