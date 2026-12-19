# GridTherm v0.6.7 — Signed P–Q and coordinated distributed energy resources

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research

Signed P–Q operating-point-centred certificates, CIGRE PV/wind nameplates, battery P/Q and daily flexible tasks, and causal three-hour rolling electrothermal planning. Six matched 48-hour scenarios, 1,728 implemented decisions and 129 signed certificate stress checks. See [methodology and results](research/cigre_der_report.md). Prior releases preserved, including [adaptive AC-OPF](research/cigre_adaptive_opf_report.md), [capacity value](research/capacity_value_report.md), [chronological reliability](research/chronological_reliability_report.md).

v0.6.6 native pandapower replay evidence (1,728 reported passes) is published separately at [evidence commit ed95c1a](https://github.com/Open-Energy-Methods/GridTherm/commit/ed95c1a711a632387f6f253d563412841efe76db). Retain that remote evidence when importing this frozen snapshot. External v0.6.7 verification pending.

## Reproduction

Use a dedicated virtual environment and pinned testing dependencies.

```sh
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.cigre_der --subset --workers 4
python -m gridtherm.cigre_der_audit
python -m gridtherm.cigre_der_review
```

Optional external verification:

```sh
python -m pip install -e '.[test,benchmark]'
python -m gridtherm.cigre_der_external
```

The external runner reads frozen schedules, writes only to `external_benchmarks/cigre_v067`, exits nonzero on any failed comparison. All results are deterministic scenario studies, not operational ratings or annual reliability estimates. SHA-256 manifest `research/freeze_manifest_v067.sha256` covers this snapshot excluding itself. Independent RTS-GMLC, PRAS, Alliander, SINTEF and manufacturer data remain outstanding. Local release; no GitHub publication implied.
