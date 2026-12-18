# GridTherm v0.6.3 — Chronological asset-aware reliability

Independent Open Energy Methods research prototype using public transformer experiments and a synthetic distribution network. No affiliation with KTH, READY, SINTEF or the data authors. AI-assisted implementation and analysis; independently review before external submission. Not an operational asset rating or reliability assessment tool.

## Current research

128 synthetic years per outage model, three matched availability models, five causal dispatch policies, 1,920 policy-year replays and 16,819,200 scored hours. All specified electrical and thermal checks passed. Exact stationary Markov benchmark and paired annual uncertainty estimates. Shared-weather residual reliability risk differs from independent outages even with matched marginal availability and entry rates. Failure rates and demand profiles are explicitly hypothetical. See [chronological reliability report](research/chronological_reliability_report.md). The previous forecast-driven P–Q optimisation and all earlier experimental data/results are preserved; the annual experiment uses a simpler fixed-PF feasible dispatch policy, not the prior LP.

## Reproduce

```sh
python -m pip install -e '.[test]'
sha256sum -c research/freeze_manifest_v063.sha256
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m gridtherm.reliability --years 128
python -m gridtherm.reliability_review
python -m pytest -q
```

Run from project root. Prior manifests describe their prior releases, not this release. External PRAS, pandapower and Alliander comparisons, CIGRE network extension and independent SINTEF experimental data remain pending. No islanded service, field failure-rate estimation, capacity credit or operational recommendations.
