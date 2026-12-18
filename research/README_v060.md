# GridTherm v0.6.0 — synthetic network integration

Independent Open Energy Methods research prototype using public transformer experiments. No affiliation with KTH, READY, SINTEF or the data authors. AI-assisted implementation and analysis; independently review before external submission. Prior releases and raw data retained.

## Reproduction

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m gridtherm.run --data data/raw --out results
python -m gridtherm.qualification
python -m gridtherm.ablation
python -m gridtherm.plot_qualification
python -m gridtherm.reduction
python -m gridtherm.annual
python -m gridtherm.plot_reduction
python -m gridtherm.uncertainty
python -m gridtherm.plot_uncertainty
```

Use `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for the reference run. 41 tests passed in the v0.4 reference environment. See [v0.3 report](research/reduction_report.md) and [v0.2 report](research/qualification_report.md). Outputs in `results/v030/`. M2R reduces the log-Jacobian condition number from ~211562 to ~54 without material change in development errors. Annual force sensor-based estimation and thermal conditional replay evaluated chronologically, including negative findings. Neither force prediction nor temperature model is an operational rating or validated mechanical condition model. Separate calibration across years; no assumed equipment transfer. Published outputs are comparison references, not held-out competing models. Original data attribution: Madshaven et al. (2024), DOI 10.3390/en17122898; Bærug et al. (2025), DOI 10.5281/zenodo.17223516 (CC BY 4.0, SINTEF Energi AS); Bærug et al. (2026), DOI 10.1109/TPWRD.2026.3706135.

## v0.4 findings
See [uncertainty report](research/uncertainty_report.md) and `results/v040/`. Causal force estimation improves with recent force observations; simple residual persistence beats the mean-reverting model in Q4 point accuracy. Thermal Bayesian intervals under-cover; validation scaling only partially resolves this. Q4 is reused development evidence, not blind independent validation.

## v0.4.1 statistical and external numerical qualification
See `research/statistical_qualification.md` for DynaSpring comparison, marginal Bayesian mechanical inference and controlled missing-observation experiments. `research/external_validation_protocol_draft.md` documents the proposed prospective validation procedure. Existing data remain development evidence.

## v0.4.2
Expanded Bayesian grids, sign-constrained alternative, initial SBC, rolling-origin thermal calibration, gap bridge estimates, correlated uncertainty cascade, published loading-guide equation verification and prospective external scoring protocol. See `research/qualification_v042.md` and `research/external_validation_protocol_v042.md`. All data remain development evidence. Alliander direct execution pending. The archive is not an operational rating tool.

Run from project root, after installation (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`):

```sh
python -m gridtherm.bayes_calibration
python -m gridtherm.sign_qualification
python -m gridtherm.rolling
python -m gridtherm.gap_qualification
python -m gridtherm.cascade_uncertainty
python -m gridtherm.loading_guide
python -m gridtherm.plot_v042
python -m pytest -q
```

Optional: after installing the upstream `transformer-thermal-model` package and its dependencies, run `python -m gridtherm.loading_guide --external`. The command does not fake a comparison when the upstream package is unavailable. The prospective scorer is `python -m gridtherm.external_validation --help`.

## v0.5.0 — Measurement value and engineering decisions

Run `python -m gridtherm.decision_value` then `python -m gridtherm.decision_review` from the project root (with `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). See [decision-value report](research/decision_value_report.md). This is a retrospective, conditional monitoring experiment using current measured temperature proxies, not a future-driver forecast, equipment safety assessment, or real economic recommendation. All force thresholds and decision/monitoring costs are hypothetical. Prior training and calibration archives are assumed densely observed regardless of deployment schedule; incremental costs apply only to scheduled reads in the evaluation month. Results include ex-post policy sensitivity and a separate chronological selection test. Synthetic Gaussian information/EVSI cases are not transformer validation. No external data or manufacturer parameters added.

The v0.4.2 frozen manifest remains historical: the exact original archive is `GridTherm_v0.4.2.zip`; the original README and pyproject have been preserved in `research/frozen_v042/`. The v0.5.0 manifest is `research/freeze_manifest_v050.sha256`. The external validation protocol remains a draft pending new-data metadata and independent custody; it has not been registered. No field rating claims.

Run `python -m gridtherm.posterior_decision` for the separate 24 h Bayesian optional-reading decision study. The model-based EVSI is positive on average but the realised loss increases in the illustrative scenario. This is a negative development finding, not a claim about actual transformer safety or monitoring economics.

## v0.5.1 — Sequential and robust monitoring

See [adaptive monitoring report](research/adaptive_monitoring_report.md). Run `python -m gridtherm.adaptive_monitoring`, `python -m gridtherm.continuous_monitoring`, and `python -m gridtherm.plot_adaptive`. Compare 18 candidate schedules using calibration-only selection, including a two-estimate minimax decision rule and worst-block regret criterion. Continuous replay retains previously acquired force information across month boundaries, with both archive-assisted recalibration and a frozen model/policy. A daily fixed reference remains highly competitive; gains are scenario- and information-dependent. All thresholds and costs hypothetical. Existing 2024 data remain development evidence. No GitHub push performed. The v0.5.0 README and project metadata are preserved in `research/frozen_v050/`; its original full archive is unchanged. Current integrity manifest: `research/freeze_manifest_v051.sha256`.

## v0.5.2 — Finite-horizon controlled sensing

See [sequential optimisation report](research/sequential_optimisation_report.md). Run `python -m gridtherm.sequential_dp` and `python -m gridtherm.sequential_audit`, then `python -m pytest -q` from project root. Approximate Gaussian belief-state dynamic programming, 24/72-hour receding horizons, explicit weekly attempt caps, frozen continuous evaluation, April-only heuristic selection, sensitivity and synthetic Bellman verification. All thresholds and costs hypothetical, and all 2024 data previously examined. No operational safety/rating recommendation. Current manifest `research/freeze_manifest_v052.sha256`; prior metadata preserved in `research/frozen_v051/`. No GitHub push performed.

## v0.6.0 — Synthetic network integration and nonlinear AC screening

Run `python -m gridtherm.network_dispatch`, `python -m gridtherm.network_ac_screen` and `python -m gridtherm.plot_network`, then `python -m pytest -q` from project root. See [network integration report](research/network_integration_report.md). Two-zone active-power transport with nominal-voltage/fixed-PF current proxy, 36 paired synthetic weather/contingency scenarios, daily perfect-information LP dispatch, storage and load shifting, nonlinear thermal replay, bounded heating-parameter envelope, and a separate nonlinear three-bus balanced AC screening model. Transport ENS is **not** AC-feasible capacity: AC screening finds violations and local island service is not independently qualified. The thermal envelope is conditional on the specified thermal-model structure, known ambient/availability, initial temperatures, and the transport current proxy. No empirical reliability probability or real operational rating. Optional upstream check `python -m gridtherm.network_ac_screen --external` requires pandapower; upstream execution not available in the reference runtime. No independent new transformer measurements or manufacturer specifications. No GitHub push. Current manifest `research/freeze_manifest_v060.sha256`; original v0.5.2 metadata preserved in `research/frozen_v052/`.
