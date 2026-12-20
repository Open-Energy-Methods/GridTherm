# GridTherm v0.7.0-A — Dispatch qualification

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research

Integrated signed-seed recovery, 126 stress cases, eight paired annual policy-years, 18 matched 24-hour policy episodes including causal signed P-Q MPC with flexible tasks disabled, and 1159 independently checked internal sample points. Seed recovery retains more renewable generation but raises EENS slightly in all four matched years; it is not qualified as a replacement for the published annual reference. [Detailed report](research/cigre_dispatch_qualification_report.md).

Previous results and sources are frozen. [Annual dispatch refinement](research/cigre_reliability_refinement_report.md), [annual reliability pilot](research/cigre_reliability_pilot_report.md), [DER coordination](research/cigre_der_report.md), [adaptive AC-OPF](research/cigre_adaptive_opf_report.md), [capacity value](research/capacity_value_report.md). Published v0.6.9 baseline and 6155 raw external cases: [commit 26ee8ae](https://github.com/Open-Energy-Methods/GridTherm/commit/26ee8aebbdf32ec9abd4e377048ee882a2ff183e). Preserve its external_benchmarks files on any later import. This snapshot does not contain those previously published raw evidence directories. v0.7.0-A external verification pending.

## Reproduction

Use separate extracted working copy; set BLAS thread count to 1. Dedicated virtual environment, pinned test dependencies.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m gridtherm.cigre_dispatch_qualification --years 4 --workers 3
python -m gridtherm.cigre_dispatch_qualification_audit
```

Optional: `python -m pip install -e '.[test,benchmark]'` then `python -m gridtherm.cigre_dispatch_qualification_external`. Previous README and pyproject preserved in `research/frozen_v069`. Synthetic equipment and weather parameters; not independent physical validation. Future work: objective-aware seed recovery, chronological importance sampling, Monte Carlo convergence, RTS-GMLC/PRAS, manuscript.
