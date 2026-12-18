# GridTherm v0.2.0 — physical observability and model qualification

Independent Open Energy Methods research prototype using public transformer experiments. No affiliation with KTH, READY, SINTEF or the data authors. AI-assisted implementation and analysis; independently review before external submission. v0.1 files and raw data preserved.

## Reproduce from repository root

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m gridtherm.run --data data/raw --out results
python -m gridtherm.qualification
python -m gridtherm.ablation
python -m gridtherm.plot_qualification
```

Reference run used one BLAS thread (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`). 26 tests passed. See [qualification report](research/qualification_report.md) for methods, numerical results, provenance and blockers. The five models use real 2023 measured inputs and temperature targets; the previously examined final 72 h is a development holdout, not a new independent test. All results are in `results/v020/`. Original v0.1 report and metrics retained.

The 2024 annual series is used only to audit published outputs. No inferred device specifications, operational thermal rating, life or failure probability. The generic nonlinear and spring-network equations have analytical tests, but no original manufacturer's geometry or full parameter set. Source data from Madshaven et al. (2024), DOI 10.3390/en17122898 and Bærug et al. (2025), DOI 10.5281/zenodo.17223516; original SINTEF dataset CC BY 4.0, preserve attribution. Published 2026 modelling paper DOI 10.1109/TPWRD.2026.3706135. 
