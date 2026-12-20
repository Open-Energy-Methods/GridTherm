# GridTherm — research release candidate 0.7.0rc1

An independent, AI-assisted research prototype linking transformer monitoring, electrothermal AC dispatch and probabilistic resource adequacy. No operational ratings, asset failure-rate predictions, accredited capacity claims or institutional endorsement.

**Start here:** [research manuscript](research/manuscript/manuscript.md) · [claim register](research/claim_register.csv) · [verification matrix](research/verification_matrix.md) · [external replay](research/reproduction_v070e.md) · [provenance and rights](research/provenance_and_rights.md).

## Research layers

- **Measured transformer data:** retrospective thermal/force modelling, uncertainty and controlled sensing (v0.1–0.5). No blind independent physical validation.
- **Electrothermal CIGRE MV:** feasible signed P–Q allocation, causal dispatch, storage and weather-linked outages (v0.6–0.7 A/B/D). Numerical solver verification, not field validation. The v0.6.9 ranked controller remains the annual reference.
- **RTS-GMLC / PRAS:** separate reduced three-area benchmark, exact copperplate capacity convolution, chronological Monte Carlo and exact capacity-credit examples (C/D). PRAS Phase C screening passed on the user's PC; D external replay pending. These bulk-system results do not validate distribution physics.

## Quick start

```sh
python -m pip install -e '.[test]'
python tools/release_integrity.py
python -m pytest -q
```

The full external procedure reuses the known Windows environment and PRAS project, verifies A–C raw evidence and executes D. No Git writes. See [reproduction guide](research/reproduction_v070e.md). The frozen snapshot retains historical reports and result files, including negative findings. Previous release README and metadata are archived in `research/frozen_v070d/`.

Publication remains gated on external replay, raw evidence review, licensing decisions and explicit authorisation. GitHub baseline: `26ee8aebbdf32ec9abd4e377048ee882a2ff183e` (v0.6.9).
