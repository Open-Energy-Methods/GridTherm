# GridTherm v1.0.1

**Electrothermal Reliability and Capacity-Value Qualification**

Independent research software by **Abhijith Sivaprasadan, MIET**. AI-assisted implementation and documentation, with investigator review. GridTherm connects retrospective transformer condition estimation, constrained distribution-network operation and probabilistic resource adequacy through a modular verification workflow. It is not an operational rating, protection, accreditation or certified asset-management tool.

## Run a short study

Start in a checkout with Python 3.10 or 3.12. Install with `python -m pip install .`, then run this example in a directory without a file named `run.json`. The first run compiles numerical routines.

```python
from gridtherm.workflow import Scenario, replay, export, audit

result = replay(Scenario(hours=4, warmup=1, outage="T1"), "adaptive")
export(result, "run.json")
assert audit("run.json")
print(result["ens_mwh"], result["shortage_hours"])
```

This example removes the first transformer after one warm-up hour. It reports energy not served in MWh and shortage hours over the remaining three hours. The audit regenerates the record and compares every field.

[Scientific report (PDF)](research/paper/GridTherm_v1.0.1_Research_Report.pdf) · [LaTeX source and build](research/paper/) · [Observer and switching analysis](development/gt241/) · [API, migration and reproduction](research/v1.md) · [Robustness and external power flow](development/gt240/README.md)

**v1.0.1 research update.** With the ranked reference given bounded-error temperature observations, refined and adaptive MPC saved 50.36 and 41.66 MWh per synthetic year on average, while adding 24.75 and 17.13 shortage hours. In a separate transformer experiment, 58 of 60 low-voltage targets spanning loading exceeded the upper forecast bound. The 60 windows overlap a single event. See the [original v1.0.0 report](research/GridTherm_v1.0.0_Research_Report.pdf) for the initial comparison.

Version 1 stabilizes the short synthetic replay and JSON schema. The original controller algorithms remain frozen. Among 11 stress cases, ten returned 80 hourly decisions that passed a second AC solver. Complete solver loss returned no decision. The scientific limits below still apply.

[Historical v0.7 manuscript (PDF)](research/manuscript/manuscript_final.pdf) · [Manuscript source](research/manuscript/manuscript_final.md) · [Qualification record](PUBLICATION.md) · [Claim register](research/publication_v070/claim_register_final.csv) · [Verification matrix](research/publication_v070/verification_matrix_final.md) · [Reproduction guide](research/reproduction_v070e.md)

## v0.9.3 — thermal forecast evaluation

The [research report](research/GridTherm_reliability_report.md) separates synthetic grid reliability from retrospective winding temperature forecasts. [GT-239](development/gt239/README.md) found severe interval undercoverage around switching. The empirical bands and fallback are unsuitable for operational limits. See the [measurement intake requirements](research/thermal_episode.md).

## v0.9.2 — paired synthetic study

Across eight synthetic years, refined and adaptive MPC reduced annual unserved energy by 53.15 and 44.45 MWh on average versus ranked dispatch. Both increased the number of hours with shortages above 0.000001 MWh. Both reduced mean counts above 1 MWh. Read the [scientific addendum and proposed confirmation design](research/confirmation_v092.md) and [reproduction instructions](development/gt234/README.md). These eight years are a sizing study.

## v0.9.0 — four-year synthetic controller panel

Four matched synthetic CIGRE MV years (seeds 45900–45903, each 720 warm-up and 8,760 scored hours) compare ranked reference dispatch, refined MPC and adaptive MPC. All 12 policy/seed paths were independently audited within the project. The aggregate results are descriptive, not field validation or evidence of population-level confidence.

| Policy | ENS (MWh) | Shortage hours | Peak hotspot (°C) |
|---|---:|---:|---:|
| Ranked | 9,816.91 | 728 | 108.97 |
| Refined | 9,392.67 | 857 | 106.25 |
| Adaptive | 9,444.05 | 817 | 107.47 |

No simulated thermal or margin violations; refined and adaptive reduce ENS in each seed while increasing shortage hours. No controller is promoted or recommended for operation. See [qualification record](research/qualification_v090/README.md), [reproduction guide](research/qualification_v090/REPRODUCTION.md) and [changelog](CHANGELOG.md). The linked manuscript describes the v0.7.0 baseline. The qualification record above covers the new results.

## Research scope and results

| Research layer | Demonstrated scope |
|---|---|
| Transformer monitoring | Retrospective thermal and clamping-force estimation, uncertainty and controlled sensing on available data; no unseen physical validation. |
| Electrothermal CIGRE MV | Balanced AC feasibility, thermal states, renewable generation, storage and weather-linked outage models; ranked reference dispatch retained. |
| RTS-GMLC / PRAS | Separate reduced three-area adequacy model, exact capacity convolution, chronological Monte Carlo and exact capacity-credit examples. |

The v0.7.0 qualification includes 235 Windows regression tests, 1,591 newly audited pandapower comparisons (A/B/D), 12/12 expanded C PRAS statistical comparisons, 12 analytical D result rows reproduced and 56/56 D PRAS candidate-risk metric checks (28 unique configurations). Including previous releases, 8,556 external electrical comparisons were reported, of which 7,746 have raw evidence in the cumulative publication inventory. These checks are numerical/statistical, not proof of physical accuracy or equivalence.

Negative findings are retained: seed recovery can increase annual EENS, conditional sampling does not necessarily reduce overall EENS variance, greedy storage control can worsen reliability with larger ratings, and original grid-injection EFC remains unresolved. Four-year CIGRE capacity estimates are exploratory. Native PRAS capacity-credit root validation and independent physical validation are not established.

## Reproducibility fixes in v0.9.1

Read the [cache migration and verification guide](research/verification_v091.md) before resuming earlier jobs. The numerical results above remain the archived v0.9.0 panel.

## Full regression and evidence checks

Python 3.10 reference environment:

```sh
python -m pip install -e '.[test]' -c research/constraints-py310.txt
python tools/release_integrity.py
python -m pytest -q
python tools/audit_public_evidence.py
python tools/audit_annual_panel.py
```

The public evidence audit rechecks saved outputs, not new solver execution. External numerical replay uses pandapower 3.3.0 and Julia/PRAS 0.9.0; see the [original Phase E reproduction guide](research/reproduction_v070e.md) and [final publication record](PUBLICATION.md). Recreate RTS integer inputs directly from pinned source files; do not re-round the decimal display export. Private evidence and raw RTS profiles are not bundled.

## Licence and citation

Original software and original associated software documentation: [MIT](LICENSE), copyright 2026 Abhijith Sivaprasadan. Third-party material and the manuscript are outside that grant; see [third-party notices](THIRD_PARTY_NOTICES.md). Cite the software using [CITATION.cff](CITATION.cff) and credit the underlying datasets and methods. No institutional endorsement is asserted.

The archived Phase E candidate documents, original verification scripts and previous manifests remain available under `research/frozen_v070e/` and `research/publication_v070/`. No prior evidence bytes have been normalised or discarded. The [v0.7.0 baseline commit](https://github.com/Open-Energy-Methods/GridTherm/commit/01dc01e61a9655b04854dca9d5a7799e05139e80) identifies the original snapshot.
