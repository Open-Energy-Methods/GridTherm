# GridTherm v0.7.0-D — Capacity-value qualification

Independent research prototype. No operational ratings or accredited capacity claims. AI-assisted research; independently review before external submission.

Phase D: exact reduced RTS-GMLC EUE-based ELCC/EFC reference, 76 CIGRE policy-years for storage sensitivity and refined locational ELCC, monotone dedicated local backup comparator (distinct from grid-injection EFC), and paired crossing diagnostics. 227 regression tests; full-profile Python capacity replay, PRAS risk-at-candidate verification and external pandapower replay pending. [Technical report](research/capacity_value_qualification_report.md).

Phase A–C external runs reported by the user: [execution summary](research/v070abc_external_execution_report.json); raw external files are retained on the user's PC. Phase C passed its 3-SE screening threshold after 4,096-year extension, not an independent holdout.

```sh
python -m pytest -q
python -m gridtherm.rts_capacity_qualification --data-dir /path/to/pinned/rts_source
python -m gridtherm.cigre_capacity_external
```

[Previous README](research/frozen_v070c/README.md). Preserve previously published raw evidence during subsequent imports. No new GitHub changes until after Phase E and explicit authorisation.
