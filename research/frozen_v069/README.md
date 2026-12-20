# GridTherm v0.6.9 — CIGRE annual dispatch refinement

Independent Open Energy Methods research prototype using public transformer experiments and synthetic/benchmark networks. No affiliation with KTH, READY, SINTEF, CIGRE or pandapower. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or capacity accreditation tool.

## Latest research

Ranked AC-feasible annual load allocation, battery inverter reactive-power trials, 72 load-only adaptive-OPF comparisons, 168 unique policy-years (1,471,680 scored hours), four weather availability models, 16 matched annual replicates per weather mode, exact two-transformer Markov count benchmark, stationary importance sampling, updated locational capacity pilot and signed-seed recovery diagnostic. See [methodology and results](research/cigre_reliability_refinement_report.md). Prior releases preserved, including [annual reliability pilot](research/cigre_reliability_pilot_report.md), [signed P-Q DER coordination](research/cigre_der_report.md), [adaptive AC-OPF](research/cigre_adaptive_opf_report.md), [capacity value](research/capacity_value_report.md), [chronological reliability](research/chronological_reliability_report.md).

The annual model is a heuristic, not MPC or optimality proof. Four-year capacity crossings remain preliminary, firm comparator nonmonotone. The separate seed-recovery candidate is not integrated into annual results. Stationary importance sampling is not an annual EENS estimator. All outage and equipment parameters remain synthetic. v0.6.6 native pandapower evidence is published separately at [evidence commit ed95c1a](https://github.com/Open-Energy-Methods/GridTherm/commit/ed95c1a711a632387f6f253d563412841efe76db). Retain that remote evidence when importing this snapshot. v0.6.7 and v0.6.8 external passes reported by user; raw evidence pending. v0.6.9 sampled pandapower replay pending.

## Reproduction

Dedicated virtual environment, pinned test dependencies. Use a separate extracted copy for runs. Set BLAS thread count to 1 in shell or PowerShell. From the repository root:

```sh
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -q
python -m gridtherm.cigre_reliability_refine --years 4 --workers 4
python -m gridtherm.cigre_reliability_ensemble --years 16 --workers 4
python -m gridtherm.cigre_reliability_capacity_refine --workers 4
python -m gridtherm.cigre_reliability_markov_exact
python -m gridtherm.cigre_signed_seed_probe
python -m gridtherm.cigre_reliability_refine_audit
```

Optional external sample replay (not full annual reliability verification):

```sh
python -m pip install -e '.[test,benchmark]'
python -m gridtherm.cigre_reliability_refine_external
```

Previous README/pyproject frozen in research/frozen_v068; full previous release manifest retained.
