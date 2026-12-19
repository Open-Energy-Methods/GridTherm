# CIGRE annual dispatch refinement and statistical qualification pilot (v0.6.9)

## Scope and reproducibility

This research-only study extends v0.6.8, preserving the previously frozen datasets, source and results. The native CIGRE circuit is the externally compared v0.6.5 reconstruction. No real equipment rating or capacity accreditation is implied. Python 3.13, NumPy 2.3.5, SciPy 1.17.0, Numba 0.65.1 were used here. Synthetic weather, outages, demand, renewable profiles, storage and thermal parameters are inherited. See v0.6.8 report for rates, initial conditions, warm-up, topology restoration and load profiles. All annual simulations use 720-hour warm-up followed by 8,760 scored hours. Same seed and exogenous traces as v0.6.8 for common replicate/mode pairs. No future measurements. No full v0.6.7 MPC, battery degradation, flexible-demand tasks, switching/protection or grid-forming capability. This is a dispatch and statistical sensitivity study, not validation of physical reliability data.

## Method

The head-priority allocation first bisects a common load fraction and then tries additional head-bus demand. The ranked variant retains that feasible seed, fills residual demand at each bus ordered by max_i |Z_ij d_j/Re(d_j)|, and compares against a second seed starting with zero served demand and filling in the same order. Each attempted increment is accepted only after nonlinear fixed-point power flow, voltage and terminal-current checks. A ten-step line search retains feasible increments; the score is a heuristic, not a proof of marginal efficiency, and signed-flow feasibility need not be monotone. No guarantee of global optimality or intertemporal dominance. The battery active-power policy is the v0.6.8 causal charge/discharge rule. When shortage remains, energized inverters can additionally try both signs of Q=sqrt(1.2^2-P^2) MVAr at fixed accepted P, retaining only an improvement in currently served demand. The trial applies the same sign to both units, not continuous independent P-Q optimization. No reactive trial during charging. Ideal reactive power incurs no SOC cost. The battery rating is 1 MW/3 MWh per unit with 1.2 MVA inverter. Inverter losses are not modeled beyond the inherited active-power efficiency. Every accepted hourly operating point uses the actual nonlinear current and thermal replay; hourly guard thresholds unchanged.

## Static dispatch comparison

72 load-only points from the rep-0 annual demand trace; six deliberately cycled outage configurations, including blackout, with alternate 1.0/1.3 p.u. caps on in-service transformers. Identical demand, topology and current limits for all methods. Mean served demand: proportional 16.405369 MW, head priority 16.958215 MW, ranked 21.838680 MW, adaptive certified OPF 21.844096 MW. Mean absolute ranked/reference difference 0.005471 MW; largest positive reference-minus-ranked gap 0.030149 MW. Ranked exceeds adaptive in 5 cases by >1e-6 MW, at most 0.000443 MW, consistent with comparison against a conservative local reference rather than a global upper bound. Ranked recovers 99.889% of the aggregate head-priority-to-adaptive gap. This comparison excludes DER, storage and future planning; it does not qualify signed or chronological optimality.

## Annual experiments

40 policy-years: seven policies under shared weather, plus P-Q storage under the other three modes, four paired years each. Weather extension adds 48 unique policy-years (four modes x 12 additional years); 80 separate capacity runs. Total 168 unique policy-years = 1,471,680 scored hours, excluding warm-up and independent audit rerun. Weather_annual.csv contains 16 reused records from annual.csv. Capacity curves reuse zero-level baselines from annual.csv. All reported annual runs have zero detected electrical/thermal/SOC violations. Max hot spot 109.9999886 C, oil 92.3760112 C. Four-year shared-weather means:

| Policy | EENS MWh/y | LOLE h/y |
|---|---:|---:|
| static head | 10754.206 | 2508 |
| static ranked | 3624.106 | 2508 |
| thermal ranked | 3618.335 | 2508 |
| DER ranked | 2875.243 | 1654.25 |
| storage head | 5071.273 | 619 |
| storage ranked | 2498.881 | 619 |
| storage P-Q | 2320.964 | 149 |

The much lower shortage magnitude with ranked allocation and unchanged static LOLE demonstrates algorithm sensitivity. Thermal-only EENS gain under ranked allocation is only 5.771 MWh/y (0.16%); extra thermal current is still rarely useful in this heuristic and demand profile. Storage P-Q improves EENS by 177.917 MWh/y (7.12%) against ranked P-only and reduces LOLE from 619 to 149 h/y. Reactive support selected in 470 hours/y on average. These are policy-conditional effects, not capacity accreditation. EENS estimates are sample means.

## Four-mode weather ablation

Matched constant, independent weather, shared unaligned weather (a common asset driver independent of the system-weather trace), shared aligned weather. 16 paired years per mode for storage P-Q; stationary per-asset marginals matched as in v0.6.8. The paired mean EENS differences and 95% Student-t intervals: clustering +193.23 [-604.45,990.92]; cross-asset correlation +235.65 [-271.72,743.03]; alignment -151.36 [-860.72,558.00]; total +277.52 [-347.33,902.37] MWh/y. None excludes zero. Correlation and alignment decomposition is conditional on the synthetic model and sampling; negative sample alignment is not evidence that correlation is beneficial. 16 is not the previous 128-year target. Intervals approximate, year-level independent replicates, no normality guarantee for rare events.

## Independent analytical Markov benchmark and stationary importance sampling

Construct exact 4-state matched constant, 16-state independent weather and 8-state common-weather transition matrices for the transformer pair. For event indicator e and stationary row vector pi, p=pi e; count variance n p(1-p)+2 sum_{h=1}^{n-1}(n-h)[(pi elementwise e) P^h e-p^2]. Probability of at least one sampled double-down hour is 1-pi_off P_off^(n-1) 1. Under stationarity, expected double-down hours per year are 0.802656 for matched constant/independent weather and 4.646338 for shared weather (5.789x); annual count standard deviations are 3.339/3.319 and 9.178 hours. Exact any-event probabilities 0.1022/0.1014 and 0.3663. Observed means 0.875,1.0,1.5625,3.9375 for constant/independent/shared unaligned/shared aligned. The approximate 95% interval misses the analytical expectation for shared unaligned; finite samples remain noisy. Exact benchmark qualifies the synthetic two-transformer availability model calculation, not full network EENS. Initial warm-up approximates stationarity.

For stationary categorical samples only, use proposal q=.5*pi+.5*pi conditioned on both down and likelihood weights pi/q. 50,000 draws each. Exact p=0.0005304039056; ordinary estimate 0.000460 (SE 9.58955e-5, 23 event draws); mixture estimate 0.0005297834 (SE 2.37080e-6, 24984 event draws); ~40.45x observed standard-error reduction. This is a stationary rare-event benchmark, NOT chronological trajectory importance sampling or variance reduction for annual EENS. No RTS-GMLC or PRAS external reliability comparison yet.

## Location-specific load-equivalent capacity

Four paired shared-weather years. Storage P-Q with additional constant demand at designated bus (Q=0.25 P) compared to no-storage ranked DER mean EENS 2875.243 MWh/y. Sample grid [0,0.25,0.5,1,2,4] MW, piecewise linear interpolation only when monotone and bracketed. Bus 1 2.814242 MW (conditional bootstrap 2.397603–3.374018); bus 10 0.953508 MW (0.900058–1.002887). 2000 paired resamples, 100% valid in both; only four independent trajectories, intervals do not capture input or algorithm uncertainty. Revised values differ materially from v0.6.8; policy and reactive support changed. Bus 12 not retested. Grid-dependent firm comparator uses an injection capped to local requested load, no island supply, may flow to neighboring buses. Both comparator curves nonmonotone, no estimate reported, no extrapolation. This is not a universal or accredited ELCC/EFC.

## Signed seed limitation and candidate fix

Initial regression test exposed a limitation inherited from the proportional allocator: when full demand is infeasible and generation alone violates a voltage limit, it rejects even if an intermediate served-load point could work. In the annual controller this can cause renewable curtailment or rejection of an inverter trial. Keep the failed test log and explicitly test rejection and feasible fallback. Separate diagnostic (not used by annual experiment) scans 63 intermediate ray points, from highest fraction down, then performs ranked fill from the first feasible seed. Across 60 deterministic stress cases (five topologies, four demand multipliers, three renewable multipliers), 27 original feasible cases retained and all 33 original rejections recovered; all accepted points root-solver verified. Initial Numba array abs compile error corrected to np.abs, failure log retained. Finite scan can still miss a narrow feasible region; full annual rerun with candidate recovery pending. No claim that all 33 would occur in annual data.

## Qualification

610 frozen operating points from rep 0 across policy/mode combinations: independent root and fixed-point comparisons passed, max complex voltage error 1.2741e-11 p.u., terminal current 7.0977e-11 p.u., complex power residual 1.7817e-9 MVA. One complete P-Q annual trajectory including 720-hour warm-up independently replayed (9480 hours); max thermal discrepancies oil 1.404e-9 K, hot spot 1.891e-9 K, aggregate SOC error zero, active injection reconstruction 1.421e-14 MW. The replay verifies aggregate SOC and active balance, not an independently reconstructed per-device SOC trace. Annual primary EENS repeated to within 1e-6 MWh. 204 regression tests. External pandapower v0.6.9 sample replay pending; no claim that 610 samples cover all hours or capacity perturbations. v0.6.7 and v0.6.8 external comparisons reported successful by user, raw evidence not yet imported. Remote v0.6.6 evidence preserved separately on GitHub.

## Reproduction

Use existing isolated environment with BLAS threads set to 1. Run from repository root:

```
python -m gridtherm.cigre_reliability_refine --years 4 --workers 4
python -m gridtherm.cigre_reliability_ensemble --years 16 --workers 4
python -m gridtherm.cigre_reliability_capacity_refine --workers 4
python -m gridtherm.cigre_reliability_markov_exact
python -m gridtherm.cigre_signed_seed_probe
python -m gridtherm.cigre_reliability_refine_audit
python -m pytest -q
# optional external, pandapower 3.3.0
python -m gridtherm.cigre_reliability_refine_external
```

Run reproduction in a separate extracted working directory to preserve frozen results. Timings are descriptive; no controlled performance benchmark against adaptive OPF. Next priorities: integrate signed seed recovery and rerun matched years; full P-Q reference audit including SOC/time-coupled MPC, extend ensembles to convergence target; chronological importance sampling and PRAS/RTS-GMLC benchmark; physical transformer/outage model data.
