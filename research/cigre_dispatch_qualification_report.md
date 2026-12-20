# v0.7.0-A — Dispatch qualification and signed-seed integration

**Status:** local candidate, not an operational rating or accredited capacity model. Baseline published main commit `26ee8aebbdf32ec9abd4e377048ee882a2ff183e`. Existing v0.6.9 implementations, results and manifests preserved. AI-assisted research prototype. Independent pandapower qualification of this release is pending.

## Method

`cigre_dispatch_qualification.py` retains the v0.6.9 ranked policy and its original feasible results. On rejection only, the selector tries the v0.6.9 diagnostic `recover_seed` (63 fractions on the served-load ray, descending, then ranked feasible increments). Every accepted increment uses nonlinear fixed-point power flow. Zero positive demand is explicitly guarded to avoid division by zero. The initial renewable dispatch, battery discharge trials and reactive trials use this selector. Existing renewable/firm curtailment fallback is retained. Recovery counts are allocation trials, not necessarily hours or final implemented points. No optimality or global feasibility guarantee. The new chronological function preserves the old controller when recovery=False; all four baseline annual EENS values reproduce exactly. This is a separate module so the previous release is unchanged.

## Stress study

Six topologies (codes 0,1,2,4,8,3), load factors 0.02,0.05,0.1,0.7,1,1.1,1.3, generation factors 0.5,1,1.5. Generation above 1 is off-nameplate stress, not proposed operation. Original 77/126 feasible; recovery 110/126, 33 additional, 16 unresolved under fixed generation. All accepted points passed independent internal root checks. Four net export cases, maximum 0.797567 MW. Rejected cases are not proven infeasible. Curtailment fallback remains necessary. Topology 3 is blackout, with zero connected demand and generation.

## Annual paired experiment

Four matched replicates, shared-weather synthetic availability, 720 h warm-up and 8760 scored hours per controller. Eight policy-years, 70,080 scored hours. Same annual generator, parameters, storage locations and starting states. Old vs recovered mean EENS 2320.964483 vs 2350.021741 MWh/year; mean LOLE 149 vs 146.75 h/year; renewable used 6547.061461 vs 6624.713952 MWh/year. All 1282 scored recovery attempts succeeded; warm-up separately recorded. EENS increases in all four paired years (2.419,65.895,11.992,35.923 MWh). No claim of reliability improvement. More renewable utilisation and reduced LOLE coexist with slightly higher shortage severity/energy. Recovery changes the heuristic's selected point and subsequent SOC/thermal trajectories. Retain the old policy as the primary reference until objective-aware alternatives are qualified. Four replicates do not establish population-level conclusions.

## Matched signed P-Q MPC comparison

Six predeclared v0.6.7 weather/event input pairs; evaluate hours 24–47 with eight-hour outages at 28–35, using the annual restoration topology rule (all healthy ties on active feeder/transformer loss), not the original v0.6.7 switching schedule. Three policies on identical inputs, same zero initial SOC and thermal initialisation at 0.55 p.u., own evolving state. Flexible tasks disabled by zero remaining energy in MPC, because the annual controller does not implement these tasks. The causal three-hour MPC uses prior-day observations plus current innovation and topology persistence; no future observations. Horizon truncated at episode end. Both retain native renewable capacities and same hypothetical batteries. Policy charging thresholds, charge/discharge decisions, reactive dispatch and terminal objectives differ; this is a policy comparison, not an isolated solver ablation. MPC uses a terminal SOC reward; final SOC is not forced equal. No claim of a global optimal reference.

Mean ENS per 24 h: original ranked 75.509061 MWh, recovered ranked 75.088514, MPC 72.613054. Mean LOLE 6.166667,5.833333,10 h. Mean final SOC 0,0,1.290696 MWh. MPC uses all 20.501724 MWh mean available renewable energy, as does recovered ranked; original 18.912153. MPC improves ENS vs recovered ranked in four of six cases, worsens it in two. All 144 MPC refinements accepted; no refinement exceptions. Mean observed wall time 0.0512,0.0665,9.3462 seconds per 24h episode, respectively; concurrent execution and compilation/cache effects make this indicative only. MPC has more shortage hours but lower mean energy not served. Thus accelerated heuristic is not interchangeable with MPC, and annual storage capacity estimates need policy-sensitivity treatment. No full-year MPC was executed.

## Qualification

All chronological implemented points were checked internally by their controller. No recorded physical violation. Independent root+thermal replay of recovered replicate 0: 9480 hours including warm-up. Additional root/fixed-point comparisons of 1159 saved points (110 stress,617 annual sample,432 all matched episode decisions) passed, max complex voltage difference 7.091e-11 p.u., current 1.468e-10 p.u. Annual maximum hot spot 109.999854 C and oil 91.544129 C. 209 regression tests pass. External runner replays these 1159 saved points against native pandapower 3.3.0; not a replay of every annual hour. External solver not installed in authoring runtime. Sampled electrical agreement does not validate synthetic thermal parameters or reliability statistics. Raw evidence v0.6.6–v0.6.9 already on published main and must be preserved during later publication.

## Reproduction

Use the isolated Python environment. From repository root, set BLAS threads to one. Run `python -m gridtherm.cigre_dispatch_qualification --years 4 --workers 3 --out results/v070a` in a separate extracted working copy; then `python -m gridtherm.cigre_dispatch_qualification_audit` and `python -m pytest -q`. Timing fields are not byte-reproducible. Optional native solver audit: `python -m gridtherm.cigre_dispatch_qualification_external`. The frozen result archive includes the original execution log, audit and tests. No changes were pushed.

## Next

Implement objective-aware selection of recovered vs curtailed dispatch, validate signed curtailment fallback and chronological effects before replacing v0.6.9. Separately undertake v0.7.0-B chronological importance sampling and convergence diagnostics; PRAS/RTS-GMLC and physical validation remain pending.
