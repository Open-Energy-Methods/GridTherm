# GridTherm v0.6.4 — Conditional capacity value and correlated risk

Independent Open Energy Methods research prototype using public transformer experiments and a synthetic distribution network. No affiliation with KTH, READY, SINTEF or the data authors. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating, field reliability assessment or capacity accreditation tool.

## Latest research

Risk-equivalent load and ideal local firm-supply estimates from 24 paired synthetic annual trajectories per outage model; 128-year decomposition separating shared asset stress from its alignment with demand and ambient weather; parameter sensitivity and annual-block tail uncertainty. Prior source code, datasets and results are retained. See [capacity value report](research/capacity_value_report.md) and [previous chronological reliability report](research/chronological_reliability_report.md).

## Reproduction

```sh
python -m pip install -e '.[test]'
sha256sum -c research/freeze_manifest_v064.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.capacity_value --years 24 --weather-years 128
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.capacity_refine
python -m gridtherm.capacity_tail
python -m pytest -q
```

Run from the project root. Unchanged baseline rows are reused from the included v0.6.3 results; the original simulation can be regenerated with `python -m gridtherm.reliability --years 128`. Previous manifests apply to their original release. External PRAS, RTS-GMLC, pandapower, CIGRE and Alliander comparisons remain pending, as do independent SINTEF experimental data and manufacturer configurations. No GitHub publication is implied.
