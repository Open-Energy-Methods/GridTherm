# GridTherm v0.6.5 — CIGRE MV reconstruction and electrothermal feasibility

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research
15-bus CIGRE MV numeric reconstruction from pandapower 3.3.0, multi-bus AC restriction with open-end charging, 193 randomized checks and 1,728 synthetic contingency-hour dispatches. Native pandapower CIGRE comparison **pending execution**, prior three-bus user-run 602 comparisons passed according to provided log (raw evidence not yet received). See [CIGRE research report](research/cigre_mv_report.md), [capacity value report](research/capacity_value_report.md), and prior release README in `research/frozen_v064/`.

## Reproduction
From project root, use a dedicated virtual environment.
```sh
python -m pip install -e '.[test]'
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.cigre_study
```
For optional external comparison in an isolated compatible Python environment:
```sh
python -m pip install -e '.[test,benchmark]'
python -m pip check
python -m gridtherm.cigre_external
```
The external runner writes only to `external_benchmarks/cigre_v065`. Prior results retained. SHA-256 manifest `research/freeze_manifest_v065.sha256` covers this snapshot excluding itself. Independent RTS-GMLC, PRAS, Alliander, SINTEF and manufacturer data remain outstanding. No GitHub publication implied.
