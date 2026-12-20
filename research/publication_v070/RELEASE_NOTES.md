# GridTherm v0.7.0 — Electrothermal Reliability and Capacity-Value Qualification

Research software milestone; cumulative A–E development. Author: Abhijith Sivaprasadan, MIET. Original software MIT; third-party terms and manuscript exclusions in `THIRD_PARTY_NOTICES.md`.

## Changes since v0.6.9

- A: signed-injection seed-recovery and causal/episode dispatch qualification. Retains the annual negative EENS result.
- B: exact finite-horizon severe-outage conditioning and chronological rare-event analysis, with targeted variance reduction rather than universal EENS precision claims.
- C: reduced three-area RTS-GMLC reliability benchmark, exact copperplate references and PRAS 0.9.0 comparison. Initial discrepancy retained; expanded 4,096-year ensembles pass 12/12 statistical screens.
- D: exact EFC/ELCC examples, locational CIGRE sensitivity, storage-controller counterexample and dedicated-backup comparator. 12 exact rows reproduced and 56/56 PRAS risk-at-candidate metric checks pass; no native root-solver comparison.
- E: manuscript, evidence register, CI configuration, audit and reproducibility infrastructure. 235/235 Windows regression tests, 608/608 historical frozen bytes and 81/81 uploaded evidence hashes. 1,591 new audited pandapower comparisons and 35 public evidence files.

## Limits

Research software, not peer-reviewed, operational or accredited. Independent physical validation, objective-aware annual dispatch, larger CIGRE ensembles, conventional grid-dependent EFC and independent PRAS root validation remain open. No raw RTS profiles or private logs included; incomplete upstream data-use terms and supplement-specific rights must be reviewed. All historical numerical bytes and evidence retained. Release metadata approval is not GitHub push authorisation. Hosted CI has not yet executed.
