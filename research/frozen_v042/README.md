# GridTherm v0.4.2 — statistical qualification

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
