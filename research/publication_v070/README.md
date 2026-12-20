# Post-replay publication record — 20 December 2026

This addendum supersedes pending-execution statements in the frozen Phase E draft while preserving all 608 frozen manifest entries byte-for-byte. The archived PDF and original README are pre-replay historical artifacts. The updated manuscript source is `../manuscript/manuscript_verified.md`. This package is still a release candidate (`0.7.0rc1`), not a peer-reviewed publication or an accredited tool.

## Evidence acceptance

- Uploaded external evidence: 81/81 original manifest entries verified; full ZIP SHA-256 `92cc623a80d4138aa3baa9d7fc1e8027df4f2353d3b0b3ba627795315f652c0f`.
- Frozen Phase E: 608/608, manifest SHA-256 `8812f9495284f61f94d85d7e9d01355eefaeec841c4478534edc81dd19da1000`; Windows regression 235/235 in 98.39 s.
- A/B/D raw electrical comparison CSVs matched source hashes, coverage, flags and maxima: 1,159 + 127 + 305 = 1,591 points. Previously published v066–v069 (6,155 points) are to be preserved, not re-counted as new. Cumulative reported count including v064/065 is 8,556; raw evidence for 810 earlier points is not in this package.
- C initial/final: recalculated means, SEs and screening from annual Python records and PRAS summaries, reproduced 9/12 and 12/12 respectively; exact copperplate and isolated-area values recalculated from archived exchange inputs. Final maximum combined |z| 2.419.
- D: 12 exact rows matched frozen references; independently recomputed 36 labelled integer-risk rows and six rounded crossing cases; 28 unique configurations × two metrics all within 3 SE, max |z| 1.353. 36 labelled rows include cached duplicates. This is risk-at-candidate screening, not native PRAS root validation.
- PRAS aggregate outputs are investigator-generated external evidence, not individual PRAS sample traces. No new PRAS execution performed during this review. The ten raw RTS source files were not in the upload; source hashes match pinned metadata and the previous local verifier reports checking bytes. Raw-source verification cannot be repeated from this upload alone.

## Precision finding

The decimal display export `profiles.csv` uses 12 significant digits. Re-rounding it yields 350 half-MW renewable entries differing by 1 MW from the archived integer exchange in each demand scale. All differences are at half-MW ties. Exact calculations and comparison screens reproduce using the archived integer arrays actually passed to PRAS. Do not reconstruct integer inputs from this decimal display file; regenerate from pinned source using the exporter. This is a serialization limitation, not a change to the actual archived benchmark inputs. Future work: retain round-trip precision and explicitly defined tie handling.

## Distribution decision

Public evidence includes original raw electrical rows, annual Python outcomes, PRAS aggregate risk outputs, exact/reference and comparison tables, package manifests, source provenance and selected safe logs. `evidence_inventory.csv` records the original hash and disposition of every original evidence file. Personal Windows-path logs, duplicated archives and RTS source-derived exchange tables are retained privately. The original source terms end mid-sentence in the upstream pinned README; credit DOE/NREL/ALLIANCE and confirm the complete terms before distributing those inputs. Statistical result tables are outputs, not copies of hourly input profiles.

Existing previously published transformer supplement and data remain unchanged in the frozen snapshot. MDPI's general open-access policy (https://www.mdpi.com/openaccess) includes supplementary material reuse with attribution; the specific supplemental ZIP has no embedded license. Cite Madshaven et al., Energies 2024, 17(12), 2898, https://doi.org/10.3390/en17122898, and confirm any material-specific exception before final approval. SINTEF dataset attribution and DynaSpring/pandapower notices retained. No original-project license or authorship has been assigned by the assistant. Owner approval required; public visibility is not an open-source license.

## Remaining scientific scope

No blind physical transformer validation, no operational limit or failure-rate certification, no 128-year CIGRE convergence qualification, no conventional grid-injection EFC crossing, no claim of objective-aware annual dispatch optimality. No native PRAS capacity-credit root solver comparison. No hosted CI results yet. A public release requires explicit approval and an owner-reviewed licensing decision; nothing has been pushed.
