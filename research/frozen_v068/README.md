# GridTherm v0.6.8 — CIGRE chronological reliability pilot

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research

Synthetic annual CIGRE adequacy pilot: two transformers and 15 lines, matched-marginal weather-dependent availability, renewable production and network-constrained active-power storage. 8 matched annual replicates x 3 availability models x 6 policies; 4 matched replicates for a dispatch-priority and locational capacity sensitivity, 288 policy-years total. Fast proportional allocation with nonlinear AC acceptance (not the v0.6.7 MPC). See [methodology and results](research/cigre_reliability_pilot_report.md). Prior releases preserved, including [signed P–Q DER coordination](research/cigre_der_report.md), [adaptive AC-OPF](research/cigre_adaptive_opf_report.md), [capacity value](research/capacity_value_report.md), [chronological reliability](research/chronological_reliability_report.md).

v0.6.6 native pandapower evidence is published separately at [evidence commit ed95c1a](https://github.com/Open-Energy-Methods/GridTherm/commit/ed95c1a711a632387f6f253d563412841efe76db). Retain that remote evidence when importing this snapshot. v0.6.7 external 1,728/1,728 passes reported by user; frozen schedule hash matched, raw evidence pending. v0.6.8 external sampled comparison pending.

## Reproduction

Dedicated virtual environment, pinned test dependencies. On Windows set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS via PowerShell environment variables. Run:

```sh
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.cigre_reliability --years 8 --workers 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.cigre_capacity_pilot --years 4 --workers 3
python -m gridtherm.cigre_reliability_audit
python -m gridtherm.cigre_reliability_review
```

Optional external sample replay (not full annual reliability verification):

```sh
python -m pip install -e '.[test,benchmark]'
python -m gridtherm.cigre_reliability_external
```

All probabilities, demand/weather trajectories and transformer thermal ratings are synthetic. Eight/four independent annual trajectories are pilot sample sizes, not converged adequacy estimates. No independent external reliability software comparison or global dispatch optimality. Local snapshot; no GitHub publication implied. Manifest `research/freeze_manifest_v068.sha256` excludes itself. Prior manifest verifies with archived README/pyproject replacements under `research/frozen_v067/`.
