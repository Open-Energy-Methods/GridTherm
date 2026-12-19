# GridTherm v0.6.6 — Operating-point-centred electrothermal AC OPF

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research

A generalized operating-point-centred AC restriction for the reconstructed CIGRE MV network, feasible local nonlinear OPF reference, and six-hour joint electrical/thermal planning. See [derivation and qualification](research/cigre_adaptive_opf_report.md). Prior releases preserved, including [v0.6.5](research/frozen_v065/README.md), [capacity value](research/capacity_value_report.md) and [chronological reliability](research/chronological_reliability_report.md).

The user-run native CIGRE v0.6.5 audit reported 204/204 passes; raw external evidence has not yet been received. External pandapower replay of the new schedules is provided separately and remains pending. Internal replay uses two numerical methods for the same circuit.

## Reproduction

Use a dedicated virtual environment and the pinned test dependencies; avoid modifying global Python.

```sh
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.cigre_opf_study --workers 4
python -m gridtherm.cigre_opf_ablation
python -m gridtherm.cigre_opf_verify
python -m gridtherm.cigre_opf_review
```

For optional external verification in a compatible isolated environment:

```sh
python -m pip install -e '.[test,benchmark]'
python -m gridtherm.cigre_opf_external
```

The external runner reads frozen hourly schedules, writes only to `external_benchmarks/cigre_v066`, and exits nonzero on any failed comparison. All results are deterministic scenario studies, not operational ratings or annual reliability estimates. Execution time columns are machine-dependent. The SHA-256 manifest `research/freeze_manifest_v066.sha256` covers this snapshot excluding itself. Prior results retained. Independent RTS-GMLC, PRAS, Alliander, SINTEF and manufacturer data remain outstanding. No GitHub publication implied.
