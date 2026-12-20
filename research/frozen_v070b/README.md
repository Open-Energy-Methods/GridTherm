# GridTherm v0.7.0-B — Chronological rare-event qualification

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research

Finite-horizon conditional Markov sampling, independently verified forward and backward probabilities, 4000 Markov paths, 48 new annual policy-years, expanded 32-pair weather comparison, 16 full conditional CIGRE years and independent root/thermal replays of two complete trajectories. Retains the published v0.6.9 ranked P-Q controller: v0.7.0-A seed recovery is an experimental candidate. Conditional sampling improves severe outage-duration contribution estimation but not overall EENS precision in this pilot. [Technical report](research/cigre_chronological_sampling_report.md).

Previous results and sources are frozen. [Dispatch qualification](research/cigre_dispatch_qualification_report.md), [annual refinement](research/cigre_reliability_refinement_report.md), [DER coordination](research/cigre_der_report.md). Published v0.6.9 baseline and 6155 raw external cases: [commit 26ee8ae](https://github.com/Open-Energy-Methods/GridTherm/commit/26ee8aebbdf32ec9abd4e377048ee882a2ff183e). Preserve its external_benchmarks files on any later import. This snapshot does not contain those previously published raw evidence directories. v0.7.0-A and B external qualification pending.

## Reproduction

Use a separate working copy with an isolated environment. Run from the repository root; set BLAS threads to one for parallel simulation.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m gridtherm.cigre_chronological_is --per-stratum 8 --years 32 --workers 3
python -m gridtherm.cigre_chronological_review
python -m gridtherm.cigre_chronological_audit
```

Optional: install `.[test,benchmark]` and run `python -m gridtherm.cigre_chronological_external`. This external runner compares only the saved electrical sample. See the technical report for statistical limitations. Earlier README and pyproject preserved in `research/frozen_v070a`.
