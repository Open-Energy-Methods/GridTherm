# GridTherm v0.7.0 — verified release candidate

**Latest qualification:** 20 December 2026. Package `0.7.0rc1`, cumulative Phases A–E. This document supersedes the pending-execution status of the frozen `README.md`. That historical README remains unchanged to preserve the qualification manifest.

| Qualification | Result |
|---|---:|
| Windows regression | 235/235 |
| Phase E frozen bytes | 608/608 |
| External evidence upload | 81/81 |
| A/B/D external electrical comparisons | 1,591/1,591 |
| C expanded PRAS screen | 12/12 |
| D exact analytical reproduction | 12/12 |
| D PRAS candidate risk | 56/56 (28 configurations) |

- [Reviewed evidence and scope](research/publication_v070/README.md)
- [Updated working manuscript](research/manuscript/manuscript_verified.md) (pre-replay PDF retained as historical draft)
- [Updated claim register](research/publication_v070/claim_register_verified.csv)
- [Updated verification matrix](research/publication_v070/verification_matrix_verified.md)
- [Public evidence audit](research/publication_v070/independent_evidence_audit.json)
- [Original reproduction guide](research/reproduction_v070e.md)
- [Data provenance and rights](research/provenance_and_rights.md)

Quick start: `python -m pip install -e ".[test]" -c research/constraints-py310.txt`; `python tools/release_integrity.py`; `python -m pytest -q`; `python tools/audit_public_evidence.py`. Recreate RTS inputs using the pinned downloader instead of re-rounding decimal exports. PRAS packages 0.9.0, Julia 1.13.3 and pandapower 3.3.0 were used for external qualification. External checks are numerical and statistical, not physical validation or accreditation.

Publication is staged for review only. The original project license, manuscript authorship, specific supplemental-data rights and explicit GitHub approval remain owner decisions. No claim of institutional endorsement or operational suitability. Do not upload the private evidence ZIP.
