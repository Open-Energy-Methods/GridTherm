# Verification and validation matrix

Final v0.7.0 verification matrix; historical Phase E and reviewed candidate matrices retained. A/B/D raw electrical outputs and C/D statistical summaries audited; earlier reported-only points are not newly verified. Successful mathematical or software tests do not imply empirical physical validation.

| Domain / verification target | Evidence / method | Status | What is not established |
|---|---|---|---|
| Source data | Original checksum and schema checks; missingness retained | Internal verified | Cross-year device identity; measured loading convention |
| Thermal integrator | Exact recurrence vs independent SciPy and loading-guide ODE | Internal verified | Field rating, manufacturer parameter identity, IEC compliance |
| Generic spring equations | DynaSpring v2.0 numerical comparisons | Internal verified on specified examples | Full upstream library equivalence, actual winding geometry |
| Thermal/force regression | Temporal splits and retrospective rolling origins | Development evidence | Independent unseen physical validation |
| Sensing DP | Discrete Bellman enumeration and synthetic Monte Carlo | Internal verified | Real event threshold, observation-cost model |
| CIGRE AC circuit / dispatch | Independent root and fixed-point solvers; pandapower 3.3.0 sampled cross-checks | Prior published v066–v069 evidence; A/B/D raw external records audited | Full-year external replay; global OPF optimality; field electrical model |
| A seed recovery | 126 stress cases; 8 annual policy-years; 18 matched 24 h episodes | Internally verified; A 1,159 audited external comparisons | Recovered policy superiority; exact equal-terminal-SOC comparison |
| B chronological conditional law | Independent forward/backward recursions, enumeration, log-ratio audit | Internal verified; B 127 audited external AC comparisons | Uniform EENS variance reduction; 128-year CIGRE convergence |
| C exact reduced RTS | Capacity convolution; source blob and independent isolated reference | External Python reproduction reported | Full RTS nodal dispatch, storage, correlated weather |
| C transport | Cut-set identity vs 64 independent LPs | Internal verified | DC/AC OPF equivalence |
| C PRAS | Actual 0.9.0 execution; deterministic toy cases; 4096/4096 screening | Reported and archived evidence audited: 12/12 cross-software and 12/12 exact-reference checks within 3 SE | Equivalence proof, independent holdout, precise base-case rare-event risk |
| D CIGRE storage and ELCC | 76 new policy-years; 305 internal AC checks; 9480 h independent replay | Internal and external numerical checks passed | Optimal sizing, universal capacity credit, independent physical limits |
| D exact RTS capacity | Full-profile connector exact calculation, independent synthetic Python tests | Full-profile Python replay passed; 12 exact rows reproduced; 56/56 PRAS metric screens at 28 configurations | PRAS native root solver validation |
| D dedicated backup | Pointwise monotone residual-service identity | Internal verified | Grid-injection EFC, actual island capability |
| D grid-dependent EFC | Nonmonotone/unbracketed heuristic curves | Open — no estimate | Monotonicity-preserving causal dispatch |
| E research claim register / integrity | Frozen path and hash audit, evidence validation helpers, figures from saved CSVs | Local tests; see `results/v070e/` | Independent peer review |
| E GitHub Actions | Linux/Windows Python 3.10 regression workflow authored | Not executed on GitHub | Hosted CI pass, fully locked cross-platform environment |
| E cumulative release evidence | Verify A/B raw hashes; audit C archived data; execute D PRAS and pandapower | Windows execution and evidence audit passed | Explicit publication authorisation and remaining data-rights review |

## Release decision rules

1. Keep all original experimental results, including unsuccessful runs. The current snapshot is not promoted to a final release simply because software tests pass.
2. Match all sampled operating-point identities and source hashes; verify the complete comparison CSV and numerical tolerances. The number of sampled solver comparisons is not the number of unique physical observations.
3. For PRAS use matched input bytes, expected configurations/sample counts and finite nonnegative uncertainty estimates. Record discrepancies and zero-variance cases. Do not select a new seed solely to obtain a pass.
4. Review D's risk-at-candidate screen separately from the exact capacity root; it is not independent root validation. Preserve earlier evidence if increasing sample count.
5. Do not publish external caches or logs before review for personal paths, rights, credentials and data-use notices. Preserve existing published v066–v069 evidence and historical commit history. No force push.
6. Original-work licensing and manuscript authorship approved. Obtain explicit owner approval for external publication and review material-specific data rights. Physical calibration and further scientific validation are open rather than silently waived.

## Post-replay results

- 235/235 regression; 608/608 frozen and 81/81 uploaded evidence hashes.
- C initial/final screens 9/12 and 12/12; D 12 exact rows reproduced and 56/56 candidate-risk checks.
- 28 unique D configurations; no native capacity-credit root validation.
- No new physical-validation or CIGRE convergence claim.
