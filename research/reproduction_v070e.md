# Reproduce the research snapshot and complete external replay

## Scope

This is the cumulative candidate (A–E). The numerical implementation and outputs through D are unchanged. Only README and package metadata are relocated from D into `research/frozen_v070d/`; all original D manifest paths remain verifiable via that relocation. CI and external qualification tools are added, not run remotely. No GitHub writes occur in any command here.

## Local baseline

Python 3.10 or later in a separate environment. On a new machine use `python -m pip install -e ".[test]"`; the optional `research/constraints-py310.txt` records the previously reported Windows direct package versions, not a fully locked dependency graph. Phase E's local environment is recorded in `results/v070e/environment.json`. Keep the actual `pip freeze` and Julia `Manifest.toml` from external runs. The existing user environment is preferable to a new install.

Run `python tools/release_integrity.py` and `python -m pytest -q` from the extracted `GridTherm` root. To regenerate manuscript figures without modifying frozen outputs, use `python tools/build_research_figures.py --output /path/to/new/figures`. PNG and SVG originals are frozen in the manuscript directory. All statistical results retain their original scenario definitions and evidence classes.

## Cumulative Windows external replay (recommended)

Extract `GridTherm_v0.7.0-E.zip` to a new `GridTherm-v070e` directory under the same parent as the Phase C extraction. This runner expects A/B raw evidence in `GridTherm-v070c/GridTherm/external_benchmarks/cigre_v070a` and `cigre_v070b`, pinned RTS source CSVs in `rts_source`, and the existing PRAS 0.9.0 Julia environment in `pras_env_v090`.

```powershell
cd "E:\New folder (2)"
Expand-Archive -LiteralPath ".\GridTherm_v0.7.0-E.zip" -DestinationPath ".\GridTherm-v070e"
$base = (Get-Location).Path
$py = Join-Path $base "GridTherm-v064-publish\.venv\Scripts\python.exe"
$c = Join-Path $base "GridTherm-v070c\GridTherm"
$initial = Join-Path $base "RTS_v070c_initial_256_1024"
$final = Join-Path $base "RTS_v070c_final_4096_4096"
if (-not (Test-Path $final)) { $final = Join-Path $c "external_benchmarks\rts_v070c" }
cd (Join-Path $base "GridTherm-v070e\GridTherm")
$env:PYTHONPATH = (Resolve-Path .\src).Path
$out = Join-Path $base ("GridTherm_v070e_evidence_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
& $py tools\qualify_v070e.py --prior-root "$c" --initial-c "$initial" --final-c "$final" --out "$out" --pras-samples 1024
```

This executes the complete regression suite, verifies historical A/B raw hashes/coverage/statuses, copies and recomputes both C screens, checks pinned RTS source data and PRAS version, runs deterministic PRAS toy examples, executes 305 native pandapower D comparisons, reproduces 12 exact D full-profile capacity-credit rows, and executes PRAS for the 36 labelled candidate-risk rows (duplicates cached by unique model/shift/scale). It captures the actual unique configuration count, per-metric screen outcomes, package versions, Julia project/manifest, logs and final frozen/evidence hashes. A/B are not rerun by default because their raw evidence already exists and is checked against the prior reported hashes; add `--replay-ab` to run a fresh separate comparison as well. C is re-audited, not resimulated. If any prior file is missing, the runner fails rather than fabricating it. `--preflight` only checks paths, installed tools and the frozen manifest. It does not certify external results.

The output directory must be new. No external evidence is overwritten. A C working copy is used for re-analysis so the copied original outputs remain unchanged. The RTS source cache receives the upstream notice only if absent. The runner does not install packages or alter the frozen release. The prior 4,096-year C experiment is not an independent holdout. The D capacity screen may legitimately produce `investigate` or `unresolved_zero_variance`; its execution can finish with those statuses. Retain the output, review the numerical values, and if needed rerun using a new evidence directory and `--pras-samples 4096`. Do not claim exact stochastic root agreement from risk samples near roots.

## Evidence handoff

Review `qualification_status.json`, `evidence_manifest.sha256`, the A/B/D summaries, C `recomputed/cross_software_qualified.csv`, and D `capacity_v070d/capacity_comparison.csv`. Keep the raw evidence directory and the original C archives. Send the console summary or status JSON first; do not blindly upload all logs and input caches publicly. Any eventual publication should verify raw bytes against the frozen manifest, retain v066–v069 public evidence, retain source notices and preserve the original initial/final C comparison. The future publication script must be separately reviewed and explicitly authorised. The runner contains no Git operations.
