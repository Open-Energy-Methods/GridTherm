# GridTherm v0.7.0

**Electrothermal Reliability and Capacity-Value Qualification**

Independent research software by **Abhijith Sivaprasadan, MIET**. AI-assisted implementation and documentation, with investigator review. GridTherm connects retrospective transformer condition estimation, constrained distribution-network operation and probabilistic resource adequacy through a modular verification workflow. It is not an operational rating, protection, accreditation or certified asset-management tool.

[Scientific manuscript (PDF)](research/manuscript/manuscript_final.pdf) · [Manuscript source](research/manuscript/manuscript_final.md) · [Qualification record](PUBLICATION.md) · [Claim register](research/publication_v070/claim_register_final.csv) · [Verification matrix](research/publication_v070/verification_matrix_final.md) · [Reproduction guide](research/reproduction_v070e.md)

## Research scope and results

| Research layer | Demonstrated scope |
|---|---|
| Transformer monitoring | Retrospective thermal and clamping-force estimation, uncertainty and controlled sensing on available data; no unseen physical validation. |
| Electrothermal CIGRE MV | Balanced AC feasibility, thermal states, renewable generation, storage and weather-linked outage models; ranked reference dispatch retained. |
| RTS-GMLC / PRAS | Separate reduced three-area adequacy model, exact capacity convolution, chronological Monte Carlo and exact capacity-credit examples. |

The v0.7.0 qualification includes 235 Windows regression tests, 1,591 newly audited pandapower comparisons (A/B/D), 12/12 expanded C PRAS statistical comparisons, 12 analytical D result rows reproduced and 56/56 D PRAS candidate-risk metric checks (28 unique configurations). Including previous releases, 8,556 external electrical comparisons were reported, of which 7,746 have raw evidence in the cumulative publication inventory. These checks are numerical/statistical, not proof of physical accuracy or equivalence.

Negative findings are retained: seed recovery can increase annual EENS, conditional sampling does not necessarily reduce overall EENS variance, greedy storage control can worsen reliability with larger ratings, and original grid-injection EFC remains unresolved. Four-year CIGRE capacity estimates are exploratory. Native PRAS capacity-credit root validation and independent physical validation are not established.

## Quick start

Python 3.10 reference environment:

```sh
python -m pip install -e '.[test]' -c research/constraints-py310.txt
python tools/release_integrity.py
python -m pytest -q
python tools/audit_public_evidence.py
```

The public evidence audit rechecks saved outputs, not new solver execution. External numerical replay uses pandapower 3.3.0 and Julia/PRAS 0.9.0; see the [original Phase E reproduction guide](research/reproduction_v070e.md) and [final publication record](PUBLICATION.md). Recreate RTS integer inputs directly from pinned source files; do not re-round the decimal display export. Private evidence and raw RTS profiles are not bundled.

## Licence and citation

Original software and original associated software documentation: [MIT](LICENSE), copyright 2026 Abhijith Sivaprasadan. Third-party material and the manuscript are outside that grant; see [third-party notices](THIRD_PARTY_NOTICES.md). Cite the software using [CITATION.cff](CITATION.cff) and credit the underlying datasets and methods. No institutional endorsement is asserted.

The archived Phase E candidate documents, original verification scripts and previous manifests remain available under `research/frozen_v070e/` and `research/publication_v070/`. No prior evidence bytes have been normalised or discarded. Hosted CI and a GitHub release tag require actual publication; local tests alone do not establish hosted CI success.
