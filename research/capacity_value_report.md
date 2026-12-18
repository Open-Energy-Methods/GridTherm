# GridTherm v0.6.4 — Conditional capacity value and weather-risk decomposition

## Scope
This is a continuation of the synthetic two-zone, three-bus balanced distribution-network experiment, not an actual grid accreditation, operational rating or field failure-rate assessment. The same causal fixed-PF dispatch, battery and task policy, AC certificate, nonlinear fixed-point power flow and upper-bound thermal model from v0.6.3 are retained. The capacity study is not the full P–Q receding-horizon LP from v0.6.2. No repository write or publication was performed.

## Design and reproduction
From project root, after installation (`pip install -e '.[test]'`):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.capacity_value --years 24 --weather-years 128
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.capacity_refine
python -m gridtherm.capacity_tail
python -m pytest -q
```

The first command resets the coarse results; the refinement is idempotent on a completed table and uses the original coarse points plus the specified added points. Run logs include elapsed time and need not be byte identical. All unchanged baseline rows are reused from the prior `results/v063/annual.csv` (seed 630126, 720-hour warm-up, 8760 scored hours); the regression test independently reproduces one complete annual baseline. The new capacity experiment takes the first 24 annual seeds in each of two outage models, not fresh independent validation data. Each new trajectory retains the same thermal and energy states across the year and carries demand perturbations through warm-up. Costs, plant ratings, loads, failure and repair rates and weather stress are synthetic. Initial grids were selected as 0, 0.25, 0.5, 1, 2, 3, 4 MW; post-coarse refinement was chosen to resolve the crossings and expand the combined resource bracket to 5 MW. The plots and tabular summaries refer to the refined grid.

## Definitions and comparators
For a fixed reference policy B, a resource policy R and risk metric M, solve M(R,L+delta)=M(B,L). Delta is an effective load-carrying capability (ELCC) estimate for this constant, evenly divided incremental demand shape. Risk-equivalent firm supply solves M(B,max(0,L-f))=M(R,L). Firm supply is an ideal local always-available offset to base demand, equally allocated across the two zones, including while disconnected from the upstream network; no export or energy storage constraint, no direct service of flexible tasks, no claim of feasible islanded grid-forming generation. This is a local firm-supply equivalence (EFC-style), not transmission-level accredited EFC. The fixed PF representation implies a corresponding local reactive-load reduction. Compare thermal with static operation with storage present, storage with thermal operation and identical fixed tasks, and the full thermal-storage-shifting package with static operation without storage. The latter is a package, not the sum of the incremental contrasts. EENS includes base plus missed task energy; LOLE counts base-shortage hours only. These metrics differ in scope and may yield different equivalences. The reference has deliberately high risk; this is not a target reliability standard.

Linear interpolation estimates the first bracketed mean risk crossing; no extrapolation, no forced monotonicity. All 24 mean curves have zero nonmonotone steps and finite crossings after refinement. `crossing_brackets.csv` retains the actual evaluated MW brackets. The 1,000 paired annual bootstrap replicates resample candidate and reference years together; all final crossings are bracketed for all replicates. The reported percentile intervals describe sampling variability conditional on the interpolated curves and exclude discretisation error, physical model discrepancy and parameter uncertainty. LOLE is a discrete count and interpolated values are approximations, not exact roots. Capacity values are not additive or independent of reference policy, spatial allocation, load shape or risk metric.

Shared-weather estimates (MW total):

| Increment | EENS ELCC | LOLE ELCC | EENS local firm equivalent | LOLE local firm equivalent |
|---|---:|---:|---:|---:|
| Thermal headroom, storage already installed | 0.5403 | 0.7699 | 0.4764 | 0.5000 |
| Storage, thermal operation already enabled | 2.0805 | 2.3525 | 1.9193 | 2.4413 |
| Combined package vs static | 4.2529 | 4.8028 | 3.2335 | 3.1905 |

The storage increment corresponds to two 2.5 MW/8 MWh batteries (5 MW/16 MWh total); EENS-ELCC is about 42% of the power rating conditional on this benchmark and the reference configuration, not a general storage capacity factor. Compared to the matched constant outage model, the EENS ELCC shifts only modestly in these 24 years; no statistically demonstrated difference is claimed. Firm-equivalent values differ from ELCC because demand offsets can serve local load during disconnected states and because the risk function is nonlinear.

## Weather risk decomposition
Use the same original load and temperature series in all four cases, and the same asset transition random uniforms. The shared-detached case uses a separate stationary weather chain for all three assets (the first independent asset weather stream); this preserves the shared-weather joint outage distribution in expectation but removes the designed association with demand/ambient weather. Comparison of matched constant and independent-weather cases captures weather-dependent temporal clustering with matched marginal outage-entry frequency; the next contrast changes cross-asset dependence; the final contrast aligns outage stress with the load/ambient driver. This is a path-specific decomposition, not an attribution invariant to alternative intervention ordering. The last contrast changes both demand coincidence and ambient heating coincidence, not demand alone.

128-year paired mean EENS differences for the fully flexible policy:

| Contrast | MWh/year | Pointwise paired 95% t CI |
|---|---:|---:|
| Independent-weather minus matched constant | 19.45 | -51.97, 90.87 |
| Shared-detached minus independent-weather | -0.71 | -59.45, 58.03 |
| Shared-aligned minus shared-detached | 186.25 | 104.79, 267.72 |
| Shared-aligned minus matched constant | 205.00 | 128.06, 281.93 |

The estimated cross-asset-only contrast is inconclusive, not evidence that correlation is harmless. The alignment contrast accounts for most of the mean total difference in this decomposition. LOLE contrasts have CIs crossing zero. Exact simultaneous transformer unavailability remains 0.05304% in both shared cases compared with 0.00916% for independent assets; the detached 128-year estimate is 0.05913% with annual-bootstrap interval 0.04165–0.07920%. The aligned case is 0.05556% (0.03763–0.07545%). Annual blocks are used rather than treating correlated hours as independent. Rare topology estimates remain noisy; no importance-sampling or rare-event guarantee is claimed.

## Failure and repair rate sensitivity
Scale all synthetic failure hazards or repair rates by 0.5 or 2, holding weather and demand fixed and comparing on 24 common seeds. The shared-weather fully flexible annual EENS changes from 875.05 MWh/year to 440.49 (half failure hazard), 1718.14 (double failure hazard), 1511.00 (half repair rate), and 492.96 (double repair rate). Repair rates are inversely related to mean repair duration. The exact 16-state stationary Markov chain provides a separate constant-load benchmark and checks the direction of changes; it is not the chronological flexibility model. These are scenario sensitivity tests, not inferred rates or a joint confidence distribution.

## Tail risk
The original v0.6.3 event catalogues were reanalysed by bootstrapping full years (1000 resamples) to preserve clustering within a year. For the fully flexible policy the 99th percentile of pooled base-shortage-event ENS is 382.18 MWh (335.60–449.51) with aligned shared weather and 260.92 MWh (235.93–277.53) with matched constant rates. Events are recorded within each scored year and may be censored at boundaries. These are marginal conditional event-severity quantiles, not return periods. No rare-event variance reduction has been implemented.

## Verification and limitations
2,208 unique additional capacity replays, 128 shared-detached years, 96 rate-sensitivity replays: 2,432 new policy-years / 21,304,320 scored hours. Capacity table has 2,784 rows including zero-increment baseline reuse and duplicated shared resource-policy curves; weather table has 512 rows (384 reused), rate table has 120 rows (24 reused). Every replay runs the original nonlinear fixed-point AC and thermal checks: zero flagged hours across all stored results. Maximum model hot-spot 108.56 C across all stored rows; maximum oil 92.13 C. No direct independent PRAS/RTS-GMLC, pandapower/CIGRE or Alliander execution: Julia and pandapower not installed in this runtime. No actual SINTEF field failure-rate or mechanical-to-failure relationship is established. The prior 2024 transformer measurements are not used to infer outage rates. Further work should use independent benchmark systems, longer tail ensembles and out-of-sample risk-equivalent resource tests, not further unsupported claims on this synthetic case.

References for metric conventions and future external benchmarking:
- EPRI, Resource Accreditation Methods: https://msites.epri.com/resource-adequacy/resource-acredidation/resource-accreditation-methods
- PRAS, Capacity Credit Calculation: https://natlabrockies.github.io/PRAS/stable/PRAS/capacitycredit/
- RTS-GMLC public test system: https://github.com/GridMod/RTS-GMLC
