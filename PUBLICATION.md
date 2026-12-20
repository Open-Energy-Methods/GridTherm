# GridTherm v0.7.0 — verified publication record

**Release:** GridTherm — Electrothermal Reliability and Capacity-Value Qualification. **Author and copyright holder:** Abhijith Sivaprasadan (MIET). Original software MIT, with [third-party exceptions](THIRD_PARTY_NOTICES.md). Owner-approved release metadata; publication itself not yet performed. Evidence cutoff: 20 December 2026.

| Qualification | Result |
|---|---:|
| Windows regression (frozen candidate) | 235/235 |
| Phase E frozen bytes | 608/608 (historical relocations) |
| Uploaded external evidence | 81/81 |
| A/B/D external electrical comparisons | 1,591/1,591 |
| C expanded PRAS screen | 12/12 |
| D exact analytical reproduction | 12/12 |
| D PRAS candidate risk | 56/56 (28 configurations) |

- [Final manuscript PDF](research/manuscript/manuscript_final.pdf) and [source](research/manuscript/manuscript_final.md)
- [Claim register](research/publication_v070/claim_register_final.csv), [verification matrix](research/publication_v070/verification_matrix_final.md)
- [Reviewed evidence and scope](research/publication_v070/README.md) (historical pre-final-metadata addendum)
- [Public evidence audit](research/publication_v070/independent_evidence_audit.json), [evidence inventory](research/publication_v070/evidence_inventory.csv)
- [Final release notes](research/publication_v070/RELEASE_NOTES.md), [reproduction guide](research/reproduction_v070e.md)

The final release metadata changes no numerical model or benchmark results. Phase E's original README, pyproject, verifier and CI configuration are preserved in `research/frozen_v070e/`; the publication candidate manifest and overview are archived in `research/publication_v070/`. `python tools/release_integrity.py` verifies all historical relocated bytes and the new final publication manifest. The same 35 byte-exact selected public evidence files remain; 46 original evidence files remain private. The 12 historical v066–v069 evidence files are retained in the Git staging process. The previous publication record remains an immutable historical artifact.

The manuscript is a working paper, not peer-reviewed or submitted. The investigator is responsible for further author review. No operational ratings, failure-rate predictions, accreditation, physical transformer validation, native PRAS root validation or statistical equivalence claims. Specific supplemental-data rights and the complete upstream RTS data-use terms still warrant review; do not publish private hourly inputs or logs. See `THIRD_PARTY_NOTICES.md`.
