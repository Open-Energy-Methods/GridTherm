# CIGRE MV chronological adequacy and locational load-equivalent capacity pilot (v0.6.8)

## Scope and evidence

This is a synthetic multi-bus research pilot, not an operational reliability forecast, DTR rating, storage siting recommendation or capacity accreditation. The 15-bus CIGRE electrical reconstruction has already been checked against pandapower in v0.6.5–v0.6.7; v0.6.8 extends its use to stochastic annual dispatch. The v0.6.7 reported 1,728-case external result is recorded in `v067_external_execution_report.json`; the source schedule hash matches the frozen file but the user’s raw evidence is still outstanding. Preserve the published v0.6.6 evidence commit on future imports.

## Stochastic experiment

Two transformers and all 15 lines (including three normally open tie lines) have two-state availability, with conditional continuous-time transition matrices sampled hourly. For rates λ and μ, the failure transition probability is λ/(λ+μ) × (1−exp(−(λ+μ)Δt)), and the repair probability substitutes μ. Weather is an exogenous two-state chain, mean normal episode 216 h, stressed episode 24 h. Transition rates are explicitly synthetic and accelerated:

| Asset | Normal failure /h | Stressed failure /h | Normal repair /h | Stressed repair /h |
|---|---:|---:|---:|---:|
| Transformer | 0.00025 | 0.005 | 0.125 | 0.04 |
| Line | 0.000045 | 0.001 | 0.20 | 0.06 |

Use the stationary distribution of the 4-state weather/asset joint chain to compute the asset unavailability U and stationary failure-transition flux F. The matched constant chain has failure transition F/(1−U), repair transition F/U. Transformer U=0.00957222; line U=0.00138624. Three models use identical load, renewable and ambient inputs and common asset uniforms: constant matched transitions, independent weather drivers per asset, and shared system weather for all assets. Independent weather and shared weather have the same theoretical marginal U and transition flux; finite-sample observed downtime differs. The shared-weather comparison mixes cross-asset dependence and alignment with system stress; it does not isolate a causal physical failure mechanism.

Each trajectory has 720 h warm-up from all-up asset status, empty storage, and thermal initialization at 0.55 p.u. current, followed by 8,760 scored hours. Demand is a synthetic seasonal/diurnal profile with temperature and stress dependence and noise. PV/wind nameplates remain 0.21/1.5 MW; their profiles are synthetic. On loss of any normally conducting feeder line or transformer, close all surviving ties instantaneously (idealized prescribed restoration). Failed lines are removed, no supply from grid-following devices in disconnected islands, no switching delay, fault-level or protection study. Outages of idle ties are represented even though they may not matter until restoration.

## Fast annual dispatch (not v0.6.7 MPC)

The full signed MPC is too expensive for this pilot. Use a Numba-compiled causal nonlinear AC heuristic. For each topology construct padded reduced impedance Z, exact open-circuit voltage w and terminal-current matrix C. Iterate v←w−Z conj(s/v)/25 from w, rejecting nonconvergence or voltage below 0.4 p.u. Every accepted operating point must satisfy 0.95–1.05 p.u. voltage, line terminal ratings and both transformer terminal limits. No global optimum or convex certificate is claimed for this heuristic. If full connected demand is infeasible, retain an explicitly feasible bisection point along the proportional demand ray (11 iterations). Signed flows can be nonmonotone along a ray; no assumption of globally complete feasibility search. If no-load with available generation is infeasible, curtail generation and retry; no partial renewable-curtailment optimization. Disconnected demand is counted as unserved.

Use the same illustrative oil and winding heating model as earlier releases, with factors 1.08 and 1.10. A conservative 15-minute enclosure uses maxima of adjacent oil and gradient states; derive hourly current cap by bisection with inward thermal guard 1e-5 K. Static policy cap is at most 1 p.u.; dynamic cap at most 1.3 p.u. Static also respects temperature limits. A 2 × (1 MW/3 MWh) battery system has 95% charge and discharge efficiency. Active power only in annual heuristic, no inverter Q and no flexible tasks; no comparison with v0.6.7 total ENS without accounting for those changes. Discharge when it increases served demand, charge at low demand only if all connected demand remains served. No simultaneous charge/discharge; no free initial charge; charge discarded only by explicit energy losses, no island use. No terminal SOC target; carry SOC across all days and warm-up. Storage locations are 5/10 (original), 1/12 (heads), and 12/14 (second feeder). Battery P/Q flexibility and flexible tasks are not represented. Resource policies are sequential, not additive causal effects.

## Annual experiment

Eight independent annual weather/load replicates × three availability modes × six policies = 144 policy-years / 1,261,440 scored hours. The same eight seeds are reused across all policies and modes. Results below are means of the eight independent replicate-level outcomes, not 144 independent weather years. Zero violations observed (including warm-up). A complete final-code rerun reproduced all annual EENS values within 5.46e-12 MWh and sample.csv byte-for-byte. Runtime logs are indicative, not a standardized benchmark.

| Policy | Matched constant EENS (MWh) | Independent weather | Shared weather |
|---|---:|---:|---:|
| Static | 16470.61 | 16386.82 | 16946.30 |
| Thermal | 16470.61 | 16386.77 | 16946.30 |
| Thermal + renewable | 9932.79 | 9850.36 | 10445.54 |
| Original storage 5/10 | 6212.44 | 6122.04 | 6734.48 |
| Head storage 1/12 | 9729.52 | 9647.47 | 10242.15 |
| Second feeder 12/14 | 9905.08 | 9822.49 | 10421.95 |

Shared-weather original storage: mean LOLE 650.75 h/year vs 1686.25 h/year thermal+renewable. LOLE counts any unserved energy >1e-6 MWh in an hour; it is sensitive to numerical dispatch resolution. Event runs are contiguous shortage hours, censored at year boundaries, and event p95/p99 in annual.csv are within-year quantiles, not pooled event tail estimates. Very high EENS is a consequence of synthetic stressed loading and conservative allocation; not an estimate of actual CIGRE or Swedish reliability. The isolated thermal contribution is near zero: a voltage/dispatch bottleneck under this heuristic, not evidence that thermal headroom has no value generally. 

Shared vs matched-constant original-storage EENS difference +522.04 MWh/year, paired 95% Student-t interval [−1605.38, 2649.46]. Mean both-transformers-down hours 6.125 vs 1.75, but few simultaneous events and insufficient statistical power. Do not claim statistically established weather-correlation penalty. The 2/4/8-year running-mean diagnostics are in convergence.csv; no Monte Carlo convergence claim.

## Dispatch-priority and locational sensitivity

Four matched shared-weather annual replicates (subset of eight): grant residual load at bus 1 then bus 12 after common proportional allocation, retaining only nonlinear feasible points. This changes load allocation priorities and has no fairness or optimality guarantee. For original storage the mean EENS decreases from 5873.78 to 5071.27 MWh; for thermal+renewable from 9598.04 to 7114.76. Storage 5/10 still ranks first among the three tested placements, but estimated storage benefit decreases from 3724.26 to 2043.49 MWh. Paired t interval for refined benefit [1991.64,2095.34] MWh, conditional on four synthetic years. This exposes policy dependence. Do not use as a field siting recommendation.

Locational load-equivalent capacity (ELCC-style pilot) adds a constant P increment with Q/P=0.25 at one selected bus for all hours; compare original-storage EENS to the thermal+renewable/no-storage reference on the same four years. Candidate additions 0,0.25,0.5,1,2,4 MW. Linear interpolation only on monotone bracketed sample-mean curves; no extrapolation. Bootstrap resamples paired years 1000 times, reports fraction with valid crossings and conditional percentile range, not a robust confidence interval with four independent years.

| Added load bus | Interpolated crossing | Bootstrap conditional 2.5–97.5% | Status |
|---|---:|---:|---|
| 1 | 2.467 MW | 2.335–2.612 | Bracketed |
| 10 | 0.286 MW | 0.283–0.289 | Bracketed |
| 12 | Not estimated | — | Not bracketed up to 4 MW |

The target is mean EENS (7114.76 MWh/year), not LOLE or economic value. Bus 12 remains below target at 4 MW, but do not infer a firm guarantee beyond the tested range. Local firm-offset comparator: additional grid-dependent perfectly available local generation capped by local demand, zero credit when disconnected, may be curtailed on infeasibility. It is not an unrestricted firm-supply EFC definition. At bus 1 the crossing is unbracketed; at buses 10 and 12 the heuristic response is nonmonotone. No equivalent firm capacity result is established. The capacity experiment consists of 4 × (6 base priority policies + 15 positive load increments + 15 local firm offsets) = 144 additional policy-years / 1,261,440 scored hours. Total 288 policy-years / 2,522,880 scored hours, plus warm-ups, all with zero observed violations. Highest temperature across capacity variants 109.999974°C hot spot and 92.281863°C oil, illustrative limits 110/95°C.

## Verification

- 1,998 deterministic sampled operating points (every 97th hour and selected highest ENS and hot-spot hours from replicate 0 across primary policies/modes): independent root and fixed-point AC comparisons, no failures. Maximum complex voltage discrepancy 8.58e-12 p.u., terminal current 2.44e-11 p.u. Samples are not independent Monte Carlo years.
- Two complete annual replays with 720 h warm-up each (18,960 hours, 17,520 scored), original-storage policies with and without head priority, independently solved by root and original Python thermal update. Maximum hot-spot propagation discrepancy 1.052e-9 K; power-injection accounting 2.14e-14 MW; SOC balance 0 within floating arithmetic in these replays. 91 refined sample rows separately retained for native replay.
- 193 regression checks passed; 10 new tests cover matching marginal probabilities, same forcing across models, failed-tie logic, blackout, independent AC and thermal equality, allocation and energy balance, crossing rejection.
- Optional native pandapower 3.3.0 replay of 2,089 saved sample rows. It checks network reconstruction, voltages, terminal currents, slack P/Q, connectivity and saved electrical limits. It does NOT verify all annual hours or whole reliability results. Not run in development environment (pandapower not installed).
- Independent experimental transformer validation, external reliability benchmarking (RTS-GMLC/PRAS), rare-event convergence, optimal restoration and dispatch, storage Q and flexible demand remain outstanding.

## Files and reproduction

`annual.csv`, `summary.csv`, `paired.csv`, `availability.csv`, `weather_paired.csv`, `convergence.csv`, `capacity_annual.csv`, `capacity_curves.csv`, `capacity_crossings.csv`, `dispatch_sensitivity.csv`, `refined_placement_paired.csv`, `sample.csv`, `sample_audit.csv`, `refined_sample.csv`, `independent_audit.json`. `run.log` is first proportional experiment, `final_reproduction.log` is final-code rerun. `capacity_run.log` preserves execution timing; local firm-offset label clarified after execution without changing numeric results. `tests.txt` contains actual regression output. Reproduction commands in README. Output paths under results/v068; use a scratch copy to avoid overwriting frozen evidence. Seed 680019. Numba, NumPy, SciPy, pandas required.
