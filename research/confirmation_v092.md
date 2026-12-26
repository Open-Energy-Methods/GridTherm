# GridTherm 0.9.2 scientific addendum

## What the simulations establish

The [eight-seed study](../development/gt234/README.md) crossed two delay and missingness schedules with three controllers. Each path includes 720 warm-up hours and 8,760 scored hours. The 48 paths comprise 455,040 simulated hours and 420,480 scored hours. The shared plant, sensor bias and noise isolate schedule changes within a weather block. The older four-seed study also changed plant parameters. Keep its results separate.

Refined MPC saved 53.15 MWh per synthetic year relative to ranked dispatch, while adding 22.94 hours with shortages above 0.000001 MWh. Adaptive MPC saved 44.45 MWh and added 15.31 such hours. Both directions held in every schedule-averaged block. Above 1 MWh, annual counts fell on average by 2.38 and 3.50 hours respectively. Refined added two such hours on seed 45917. These counts cannot establish customer interruption frequency. No simulated thermal margin excursions occurred. Field performance remains unverified.

The archived intervals are descriptive marginal bootstrap intervals. The eight seeds supply eight independent units. For reproduction see the [paired differences](../development/gt234/paired.csv), [summary](../development/gt234/summary.csv) and [analysis](../development/gt234/analyze.py). Checkpoint recovery limits runtime comparisons. Hourly traces are generated locally.

## Proposed independent confirmation design

Choose a fixed 30 fresh synthetic years, with both schedules and all policies per year. Reserve odd seeds 45923 through 45981 inclusive, subject to confirming no previous use before launch. Freeze this plan and controller versions before viewing confirmation outcomes. Exclude all pilot and development data from the confirmation estimates. Retry interrupted jobs with identical inputs. Report failures and suspend confirmatory interpretation for any incomplete block.

For each policy subtract ranked within each schedule, then average the two differences within seed. Estimate four means across seeds, covering ENS and primary shortage hours for each MPC. Use two-sided 98.75% Student t intervals per mean for nominal 95% simultaneous coverage by Bonferroni. Report all four estimates regardless of direction. Treat the other thresholds, peak, duration and terminal sensitivity as secondary. Examine seed-level distributions and flag skew or outliers that weaken the t approximation.

Proposed half-widths are 10 MWh and 3 hours annually. These planning choices resolve roughly one fifth of the smaller observed effects. They are neither operational acceptance limits nor prespecified pilot criteria. Run `python tools/size_confirmation.py` to find the smallest n with t(0.99375, n−1) × inflated pilot standard deviation / √n within target.

| Endpoint | Pilot SD | Observed SD | SD × 1.25 | SD × 1.50 |
|---|---:|---:|---:|---:|
| Adaptive ENS (MWh) | 14.9456 | 18 | 26 | 35 |
| Adaptive shortage hours | 4.4315 | 18 | 25 | 35 |
| Refined ENS (MWh) | 15.3668 | 19 | 27 | 37 |
| Refined shortage hours | 4.9094 | 21 | 30 | 42 |

The last three columns count fresh seeds. Refined shortage hours set the design size. The 25% allowance is a sensitivity choice. Eight blocks give an uncertain variance estimate. The proposed 180 paths cover 1,706,400 hours and would require roughly 126 worker-hours at the GT-233 pilot rate. Actual precision and cost may differ. Report achieved half-widths and retain descriptive wording if precision falls short. No confirmation runs are included in this release.
