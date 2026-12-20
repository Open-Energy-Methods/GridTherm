# GridTherm v0.7.0-D — capacity value qualification

## Scope and evidence

Independent research prototype. No operational ratings or accredited capacity claims. AI-assisted research; independently review before external submission. Prior Phase C qualification: user reported 220 regression tests, 1,159+127 external pandapower passes and 12/12 reduced RTS/PRAS comparisons within three combined standard errors after the 4,096-year convergence extension. See `v070abc_external_execution_report.json`; raw external CSVs and Julia environment are on the user's computer, not in this archive. The A/B source SHA-256 values were checked against this cumulative release. The prior 256/1,024 comparison and final 4,096/4,096 comparison are separate evidence directories; neither is an independent holdout. The public baseline is v0.6.9. No GitHub push.

## Exact RTS-GMLC reference

Upstream: https://github.com/GridMod/RTS-GMLC/tree/3ece0d3725c844056132393ee252b3083dd4eab4. Same reduced copperplate model as Phase C: 73 independent conventional units, deterministic 2020 day-ahead hydro/wind/PV/rooftop PV, 8,784 hours; excludes storage, CSP, HVDC, scheduled maintenance, hydro outages and bus-level constraints. Test at 1.15 and 1.25 times the original regional demand. Add three hypothetical resources separately: 400 MW perfectly available, 400 MW independent 10% stationary FOR (450 h MTTF/50 h MTTR in the external chronological runner), and 400 MW variable wind with hourly power scaled from the total native wind profile (2,507.9 MW nameplate, 32.4538% mean capacity factor). This is not a new independent weather trace.

For baseline conventional available capacity C, baseline net demand d, additional candidate X and constant additive system demand x, risk is sum_t E[max(0,d_t+x-C-X_t)] in MWh. EFC solves R(d,C+f)=R(d,C+X), ELCC solves R(d+x,C+X)=R(d,C). In copperplate, adding firm supply f is algebraically identical to reducing net demand by f. Generator available-capacity probability mass is convolved exactly, and candidate independent outage is a two-state mixture. EUE is continuous piecewise linear; use a bracketed root within [0,400]. LOLE is a step metric; report integer-MW first-crossing brackets instead of claiming equality between steps. No time-domain storage or weather uncertainty enters this analytical benchmark.

Full upstream profiles were read via the GitHub connector, and the independent connector computation used a cumulative-probability recurrence to integrate shortage, with direct FOR. Results in `results/v070d/rts_exact_connector.csv` include unrounded and PRAS-matched rounded profiles. Python implementation (`rts_capacity_qualification`) uses cumulative mass/first moments, not the connector recurrence; synthetic exact enumeration and identity tests passed. Python full-profile replay is external because direct source acquisition into this runtime was blocked. The prior user has the pinned input files. Rounded load and base renewables are independently rounded per region, and candidate wind is rounded at aggregate system level (ties-to-even). No claim that Phase D PRAS has run. The separate Julia runner estimates risk at integer capacities bracketing the exact EUE roots; it does not use PRAS native capacity-credit root solver or estimate an independent stochastic root. It caches duplicate configurations, shares a seed, and reports individual risk standard errors without treating cases as independent paired differences. A screening pass is not proof of precise capacity-credit agreement.

Unrounded results (MW): firm EFC/ELCC =400/400 at both loads; outage 289.406/299.701 (+15%) and 319.012/331.180 (+25%); wind 20.756/20.802 and 24.440/24.547. These values are particular to the resource, fixed profile, base portfolio, load and risk definition. Low wind credit is not an industry-wide conclusion.

## CIGRE chronological qualification

Preserve v0.6.9 controller and data. `simulate_capacity` instruments the original dispatch to record nonnegative bus residual load and parameterise battery power, energy and apparent power (1.2 times power); the complete original rating trajectory matches exactly hour-by-hour. No recovery algorithm from A is silently promoted. All batteries at buses 5 and 10; 95% charge and discharge efficiency. Four paired years per shared-weather and matched-constant model. Shared model evaluates six configurations (no storage, nominal 1 MW/3 MWh per battery, 1 MW/1 MWh, 1 MW/6 MWh, 0.5 MW/3 MWh, 2 MW/3 MWh), constant mode evaluates no storage and nominal. 32 policy-years. EENS reduction for nominal relative to no storage is 554.278 shared and 562.421 constant MWh/year; four years do not establish a weather effect. Double-power includes increased apparent-power rating and shorter energy duration; cannot isolate a single causal parameter. It increases EENS under the heuristic (2,587.114 vs 2,320.964), with zero observed violations. A larger rating can follow the smaller-rating dispatch; monotone optimal reliability does not imply monotone heuristic response. Do not infer optimum sizing.

### Locational load-carrying capability

Add constant demand at one bus, Q=0.25 P, with the nominal P-Q storage policy, and match the no-storage EENS of 2,875.243 MWh/year. Retain the previous four-year bus 1 and 10 curves, add 20 policy-years for bus 12 and 24 policy-years to refine/extend bus 1, 10 and 12. The sampled mean EENS curves are monotone on the tested grids, and piecewise linear interpolants give 3.099626 MW (bracket 3–4), 0.976082 MW (0.95–1), 4.498903 MW (4–6), respectively. Paired 2,000 bootstrap resamples of the four trajectories provide conditional empirical 2.5/97.5% quantiles 2.626–3.547, 0.952–1.003, 4.263–4.754 MW, respectively. All bootstrap EENS roots were bracketed. These are exploratory intervals, not a population-confidence guarantee; interpolation error and model uncertainty are not covered. The mean LOLE target 1,654.25 h is bracketed only for bus 10 (1–2 MW); do not claim exact LOLE equality or extrapolate others.

### Nonmonotone original comparator and monotone alternative

The original grid-dependent firm-injection heuristic at bus 1 and 10 remains nonmonotone and does not reach the 2,320.964 MWh/year storage EENS. Do not quote an EFC from it. Its in-sample fixed-capacity policy menu selects the lowest mean risk among tested lower caps, not the best cap retrospectively per year. This nested policy set has monotone *in-sample minimum mean*, but is not a monotone causal dispatch repair or a holdout estimate, and remains unbracketed. Some bootstrap means are nonmonotone when the original chosen caps are held fixed.

A different comparator is dedicated, independently available local backup feeding only residual demand, without injecting into or changing the frozen grid trajectory. For hourly bus residual u and candidate k, served backup is min(u,k), optionally multiplied by the bus-energized indicator. Thus EENS and LOLE cannot increase as k increases. Island-capable means ideal separate local supply, not a validated grid-forming or islanded AC scheme. It is an EENS-equivalent dedicated backup comparator, not grid-injection EFC. 576 paired risk rows for 12 ratings (0–8 MW), three locations, two scopes, eight years. Shared-weather bus 1 reaches nominal storage EENS at 6.445 MW energized-only and 5.804 MW island-capable; constant mode 5.667 and 5.514 MW. Bus 10 never reaches target within tested levels; shared-weather bus 12 is unbracketed; constant bus 12 approximately 7.784/7.758 MW (energized/island-capable). Bootstrap validity fractions vary, so conditional quantiles must not be interpreted as unconditional CIs. No backup case reaches the storage LOLE target. Residual service is highly location dependent because the frozen load allocation determines where unserved demand occurs. Do not extrapolate or equate to firm AC supply.

## Numerical verification

76 new policy-years, 665,760 scored hours plus 54,720 warm-up hours; zero observed internal constraints, max hot spot 109.999988 C and top oil 92.840258 C. 305 saved AC points passed independent internal root/fixed-point comparison; full double-power replay covers 9,480 hours including warm-up, no violations. Maximum sampled voltage/current discrepancy 1.456e-11/8.810e-11 p.u. Max full replay hot-spot discrepancy 1.891e-9 K. Original nominal full trajectory reproduced byte-for-byte in in-memory arrays. All 227 regression tests passed (7 new). External pandapower replay on 305 points pending. No new physical validation or global dispatch optimality established.

## Reproduction

```
python -m gridtherm.cigre_capacity_qualification --years 4 --workers 4
python -m gridtherm.cigre_capacity_analysis --run-extra --refine-grid --workers 4
python -m gridtherm.cigre_capacity_audit
python -m pytest -q
python -m gridtherm.cigre_capacity_external
python -m gridtherm.rts_capacity_qualification --data-dir /path/to/pinned/rts_source
julia --project=/path/to/pras_env_v090 -t auto benchmarks/rts_gmlc/pras_capacity_compare.jl external_benchmarks/capacity_v070d 1024
python benchmarks/rts_gmlc/compare_capacity_pras.py external_benchmarks/capacity_v070d
```

Increase PRAS samples only as needed and preserve initial outputs. Phase E should consolidate the release and evidence, CI and manuscript; external Phase D verification, independent PRAS capacity-credit root assessment, objective-aware AC dispatch, larger CIGRE convergence and independent physical transformer data remain open. No publication before explicit authorisation after E.
