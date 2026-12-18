# GridTherm v0.2.0 — exploratory model qualification

17 December 2026. Independent Open Energy Methods work; not affiliated with KTH, READY or SINTEF. The 2023 and 2024 datasets remain unchanged. AI-assisted implementation and analysis, requiring independent author review before external publication.

## Reference-model reconstruction and source audit

Bærug, Madshaven, Espedal & Jaufer, *Thermomechanical Modeling of Clamping Forces in Power Transformers With Field Data Validation*, DOI 10.1109/TPWRD.2026.3706135 (accepted manuscript available on ResearchGate, accessed 17 Dec 2026). Sections III-B/C describe nonlinear average-oil, average-HV, average-LV and core thermal balances followed by a linear elastic spring network. Reference 12 points to DynaSpring, DOI 10.5281/zenodo.17175027. The reported specific device model uses manufacturer geometry, heat-run data and oil-property information, which are not supplied in the uploaded CSVs. The paper compares calculated average winding temperatures against middle-spot sensors as proxies and does not have a measured core temperature. It reports usual load factors 10–30%, maximum 43%; these descriptions do not establish the voltage/current channels' exact conventions.

`reference_physics.py` implements the generic equations with explicit supplied parameters; no device-specific defaults. `mechanics.py` implements an incremental spring equilibrium with positive tension and thermal free extension alpha*length*dT. These are mathematical reconstructions only; signed convection is an explicit modelling choice to handle reverse gradients. No original 26-component geometry, stiffness or exact thermal parameter reproduction is claimed. DynaSpring not executed. Source for 2023 experiment: Madshaven et al., DOI 10.3390/en17122898, Figure 5 and supplement. 2024 data: Bærug et al., DOI 10.5281/zenodo.17223516 (CC BY 4.0, SINTEF Energi AS). Preserve original attributions. 

## Protocol

Use five-minute subsampling of 2023 minute data, chronological fit before 192 h, final 72 h conditional replay with measured forcing. The final period was already viewed in v0.1.0; it is a DEVELOPMENT holdout, not independent confirmatory evidence. Reinitialise observed states once at boundary; latent states propagate from prior simulation. Latent core at start assumed equal to initial top-oil reading. No test target assimilated afterward. Compare M1/M2 (same equations as v0.1), M3 (top, LV hot sensor proxy, latent core), M4 (add bottom oil), M5 (add HV hot proxy). Effective paired thermal rates on a tree admit reciprocal positive capacity weights up to a common scale. Hot sensors are not volume-average winding temperatures. M4/M5 use extra targets, so comparisons confound model structure and calibration information. All parameters positive, bounded [1e-4,200], rates 1/h and gains K/h per normalised input; no claim of inferred physical masses or loss powers. Three seeded starts per model, log-space least squares, unweighted per-observation residuals, omit missing targets. All model families evaluated under two label shifts and O8 alternatives; no post-hoc label selection as truth.

## Results

| Model | Top oil RMSE K | LV hot RMSE K | Bottom oil RMSE K | HV hot RMSE K | Log-Jacobian condition |
|---|---:|---:|---:|---:|---:|
| M1 | 2.673 | 2.969 | — | — | 19.0 |
| M2 | 2.913 | 1.917 | — | — | 211562 |
| M3 | 3.018 | 1.851 | — | — | 5205309 |
| M4 | 2.468 | 2.349 | 0.650 | — | 90479 |
| M5 | 2.500 | 2.316 | 0.678 | 2.000 | 111069 |

All 15 nominal optimisation runs terminated successfully. M3 has 7/8 numerical rank at relative singular-value cutoff 1e-6; all others full at that cutoff, not proof of global identifiability. M2 b is at its lower bound. Profile objective with 15 fixed b values and remaining parameters refitted: b=0.1181 1/h raises RSS about 0.434% compared with b=0.0001 1/h. This is weak objective sensitivity over three orders of magnitude, not a confidence interval; residuals are temporally dependent. Screening uses 32 random backgrounds per parameter in a clipped local factor-of-two box and reports mean trajectory RMS change divided by log-span. Not Sobol indices and not full global uncertainty quantification. Additional models do not remove poor conditioning. O8 remains ambiguous: M4 top-oil error 2.468 -> 0.982 K with O8 kept energised; not confirmation of the alternative label.

## Measurement ablation

M5 fixed architecture, same initial sensor readings at t=0 for all configurations, common top-oil and LV hot initialisation only at test boundary. Additional measurements in fit objective only; no future target leakage. Top+LV: bottom RMSE 2.794, HV 3.752, LV 1.991; add bottom: bottom 0.739, HV 4.649, LV 2.271; add HV: bottom 0.716, HV 1.994, LV 2.274. Log-Jacobian condition respectively 515254, 92674, 111069. More sensors do not monotonically improve all targets or conditioning. This is a calibration-observation ablation, not an online sensor outage experiment or monetary value-of-information estimate.

## Published output audit (2024)

Recomputed top/bottom oil and HV/LV mid-spot proxy errors over all 8592 paired observations. MAEs 1.031, 0.733, 3.751, 2.002 K. These match the published rounded temperature MAEs (1.0,0.7,3.8,2.0). Using 300 complete paired calendar days and subtracting first observed force 229.65 kN: daily mean force MAE 6.246 kN (published 6.6); mean signed daily range error 2.120 kN (published 2.1). Daily range MAE 2.593 kN. Different aggregation/missingness rules may explain the force MAE discrepancy; not established. Published series audit, not independently fitted model validation. Annual electrical-side definitions, clock convention and exact same-device identity remain unresolved. No annual load factor conversion, cross-period prediction, fitted clamping model, operational rating or failure-risk inference.

## Next gate

Select reduced, identifiable model structures with explicit latent-core uncertainty; use additional independent experimental periods before selecting a final model. Obtain author confirmation of event labels, measurement-side/scaling metadata, and heat-run parameters; independently compare DynaSpring with the generic solver; then evaluate pressure/force models using held-out observations. No posterior intervals or Sobol indices produced in this release.
