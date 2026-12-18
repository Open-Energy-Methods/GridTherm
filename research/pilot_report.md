# GT-01 to GT-04 pilot report

## Results
Three Zenodo MD5 checksums matched; 8,592 hourly records in each 2024 CSV, 192 missing hourly timestamps relative to leap-year grid, 1,162 missing clamping records. Supplement includes 15,841 continuous minute records. Data provenance and exact headers enforced. Full statistics in `results/audit.json`.

Published 2024 calculated/observed agreement is descriptive rather than an independent holdout: top oil RMSE 1.301 K, bottom oil 0.945 K. Force-change comparison relative to first observed force is a provisional offset convention (RMSE 7.736 kN); not a reproduction of source modelling methodology.

2023 results: chronological train 0–192 h excluding split; test 192–264 h, excluding measured initial temperature. Inputs measured throughout, energisation reconstructed from experiment labels; conditional simulation, not a real-time forecast.

| Model | Oil train RMSE | Oil test RMSE | LV train RMSE | LV test RMSE |
|---|---:|---:|---:|---:|
| Independent RC | 1.077 | 2.673 | 2.915 | 2.969 |
| Coupled RC | 1.817 | 2.913 | 2.651 | 1.917 |

Coupled model lowers LV RMSE by 35.5% but raises oil RMSE by 9.0%. The coupling coefficient b sits at the lower bound (0.0001 h^-1); local Jacobian condition number approximately 2.12e5 (independent model 19.0). The better hot-spot error therefore does not validate the physical coupling. Treat inferred rates as effective predictive coefficients only. A reduced model with explicit core state and better-observed oil channels may be warranted after identifiability analysis.

## O8 sensitivity
The figure caption and narrative disagree about energisation after the final load removal. Retaining energisation in that period, without refitting, changes independent oil RMSE to 1.109 K and coupled oil RMSE to 1.441 K. LV RMSE is 2.896 and 2.334 K respectively. These large differences demonstrate the decision relevance of recording the true operating state; the better-fitting label is not ground truth and is not selected for the primary test. Shifting approximate O1/O4 labels ±2 h produces smaller changes; see full CSV.

## Next experiment
Obtain the associated Bærug thermomechanical paper and equipment/channel definitions. Before increasing model fidelity, investigate sensitivity, parameter profiling, uncertainty in event labels, core-state observability, and compare alternative reduced-order structures against locked splits. Keep 2024 independent until equipment identity and electrical conventions are established. For clamping model, use one force/pressure observation, not both as independent likelihood terms. Separate model error from measurement error, and do not infer actual failure probability from clamping or thermal ageing alone.

## Verification
15 tests: raw checksum, record counts, missing data retention, continuous transient grid, event ordering, ambient equilibrium, stable state matrices, exact integration compared to SciPy, stepwise recurrence and no look-ahead, energy balance, invalid coefficients, metric masking, schema rejection. Test results are software checks, not transformer qualification.
