# GridTherm v1.0 gap analysis and decision record

Reviewed 26 December 2026 against [v0.9.0](https://github.com/Open-Energy-Methods/GridTherm/tree/0937726be6df283189b2e7fc61e543e86bdd1b92). This document proposes work for a reproducible research release. The version sequence and acceptance criteria are proposals. The tag and its historical snapshots remain immutable.

## What a user should be able to do

Install a wheel, run a small documented example without private inputs, reproduce the saved comparison, and tell which claims depend on the synthetic model. Preserve the three controllers and expose the consequences of choosing a reliability metric. Limit the stable API to the documented workflow. Defer claims of operational rating, field accuracy, asset failure prediction or independently validated capacity credit until the corresponding evidence exists.

## The decision that changes with the metric

Run `python tools/audit_shortage_thresholds.py` from the repository root. This standard-library check reconciles 144 monthly rows with 12 annual summaries and verifies 32 paired threshold rows across the four seeds. It checks partitions, agreement between each controller's ranked reference, monotonic counts and energy differences. The counts come from archived tables. No hourly simulation was rerun.

| Shortage threshold (MWh in one hour) | Ranked hours | Refined hours | Adaptive hours | Refined minus ranked | Adaptive minus ranked |
|---:|---:|---:|---:|---:|---:|
| 0.000001 | 728 | 857 | 817 | +129 | +89 |
| 0.01 | 728 | 856 | 814 | +128 | +86 |
| 0.1 | 728 | 828 | 776 | +100 | +48 |
| 1.0 | 710 | 692 | 686 | −18 | −24 |

The small-shortage penalty persists at 0.1 MWh. At 1 MWh, adaptive has the fewest exceedance hours, while refined has the lowest total ENS across all magnitudes. Refined saves 424.24 MWh and adaptive saves 372.85 MWh over all four years. A difference in hours does not identify a difference in interruption events or affected customers. Retain the original 1e-6 threshold as primary. Report all four thresholds prospectively. The available grid does not locate a precise crossover.

Source tables are [annual results](qualification_v090/annual_controller_comparison.csv) and each seed's [paired counts](qualification_v090/45900/paired_shortage_thresholds.csv) and [monthly records](qualification_v090/45900/month.csv), under 45900 through 45903.

## Release priorities and acceptance tests

### 0.9.1 — trust fresh runs and detect invalid evidence

1. **Completed cache reuse.** In [the runner](../development/gt228/run.py#L46-L53) a matching filename returns before input generation. An isolated probe of the study function returned a three-byte invalid gzip as a cache hit. Downstream reads may reject malformed data. Stale but valid rows are the greater risk. Fingerprints currently guard partial checkpoints separately. Compute a common identity over source, configuration, seed, mode, environment and generated inputs before reuse. Store a digest, row count and schema with each final file, publish atomically and fail closed on missing metadata. Test a valid hit and changed source, inputs, mode, row order, truncated file and absent manifest. Prove an interrupted replay matches a clean short run.
2. **Standalone evidence checks.** Changing only thermal_violations from 0 to 1 in a temporary copy failed [the annual audit](../tools/audit_annual_panel.py) normally and passed under Python -O, which strips assert statements. The separate hash check still protects frozen bytes. Replace scientific acceptance asserts with explicit exceptions or reject optimized execution upfront. Require nonzero exit for each corrupted ledger, missing seed, violation, restart discrepancy and invalid threshold partition in both modes. Keep the historical outcome test separate from validation of new scenarios so a legitimate loss by an MPC controller remains reportable.
3. **Distribution checks.** [Current CI](../.github/workflows/research-ci.yml) exercises editable installs with Python 3.10 on Ubuntu and Windows. The [annual reference](qualification_v090/REPRODUCTION.md) uses 3.12. Add a wheel and source-distribution build, install each into a clean environment outside the checkout, verify version and imports, and run a minimal example from a temporary directory. Test 3.10 and 3.12 explicitly, publish resolved environments and limit support claims to tested versions. Keep full evidence checks in the checkout. Verify that missing data produces an actionable error.
4. **Evidence inventory.** Freeze new audit code and tests in the next manifest and test file-set equality against tracked paths with documented exclusions. Preserve v0.9.0 manifest bytes and earlier relocation checks. Distinguish files checked by the release verifier from later development additions. The historical [gate](qualification_v090/gate.json) records the pre-release state and should remain clearly dated.

### 0.9.2 — establish what generalizes

Lock the endpoint definitions, policy settings, holdout seeds and exclusion rules before generating new outcomes. [Seed parity](../development/gt228/run.py#L52) assigns stress or sampled telemetry, so the four archived paths do not isolate telemetry effects. Cross each new weather/outage realization with both telemetry regimes, using matched exogenous inputs across all three policies. Start with a proposed eight new weather seeds × two regimes × three policies, or 48 paths and 455,040 chronological policy-hours. Benchmark one complete block first. Record solver failures, rescue actions, runtimes and checkpoint costs.

Treat the weather realization as the independent unit. Preserve both regimes in each resampled block. Report per-seed paired ENS differences, shortage hours at all thresholds, contiguous episode duration, peak severity, worst seed, thermal margin and terminal SOC sensitivity. Show raw paired points and uncertainty. Use the pilot to size a separate confirmation set against a prespecified precision target and compute budget. If precision is inadequate, retain descriptive wording. Never count the hourly rows or two regimes as independent years. Require complete pairing or an explicit missingness analysis before comparison. No release test should require a preferred controller to win.

### 0.9.3 — thermal evidence, starting in parallel now

Inventory available sensors, timestamp alignment, load, ambient, cooling state, calibration and rights before fitting. Reserve an untouched experiment or transformer, with a record of what previous model development already used. Freeze coefficients and uncertainty bands, compare against persistence and a simple thermal baseline, and report oil and winding errors separately. Include signed bias, absolute error, peak underprediction, timing error and interval coverage by load and cooling regime. Derive acceptance limits from instrument uncertainty and intended use before opening the holdout. A repeated split of already examined observations cannot establish independent field validation. If no eligible observations are available, publish synthetic verification and retrospective results with this limitation. Do not equate simulated winding truth with a measured hotspot.

### 0.9.4 — robustness and independent numerical checks

Stress delayed and missing sensors, forecast bias, topology changes, low SOC and solver failure individually, then test selected interactions. Perturb future inputs while holding the observed prefix fixed and verify that the current action does not change. Check actual and bounded thermal peaks, disconnected load, power balance, energy closure and fallback reasons. Keep failed cases in the denominator. Require every accepted action to meet documented constraints within declared numerical tolerances or produce an explicit infeasibility result.

Replay a stratified selection of new controller operating points in an independent AC solver, including reverse flow, switching and near-limit cases. Preserve inputs, versions, tolerances and failures. The [historical matrix](publication_v070/verification_matrix_final.md) covers earlier comparisons. PRAS screening at candidate capacities cannot certify a native capacity-credit root. For any new root claim, independently bracket and solve the same risk target with matched definitions and uncertainty. Keep capacity credit outside the controller claim otherwise.

### 0.9.5 to 1.0 — define and freeze the supported workflow

Expose a small documented interface for scenario construction, policy replay, result export and audit. Specify units, time origin, warm-up, action timing, missingness, randomness, solver status, schema version and compatibility guarantees. Keep historical reconstruction scripts internal. Require a second user or clean CI environment to run the public example using only documented instructions. Include a migration example, dependency support table, changelog, model limitations, rights review and an evidence index mapping claims to commands and outputs.

For 1.0, gate release on clean distribution tests, cache rejection tests, both audit modes, an independent short replay, documented statistical scope, published failure cases and a stable interface. Require new independent physical evidence only for new empirical claims. Hold operational use and accreditation outside this research release. Keep private recovery data and restricted third-party inputs out of distributions.

## Scope of this review

The published merge passed [hosted CI](https://github.com/Open-Energy-Methods/GridTherm/actions/runs/51901232667). This review inspected selected source and archived evidence, reran the aggregate audit, and exercised targeted negative controls in temporary copies. It did not repeat the expensive annual solver campaign, external solver studies or laboratory work. The roadmap adds a separate threshold check and tests. The two defects above remain open on the release.
