# GT-234 prospective synthetic panel

Freeze eight odd seeds 45907 through 45921 inclusive in steps of two so the GT-227 verifier regenerates the sampled plant. Exclude all pilot seeds. Cross both latency schedules with all three unmodified GT-233 controllers. Retain all six paths per seed, no substitutions. Stop inference on any missing or invalid path. Preserve the GT-233 scoring, physical and restart checks.

Primary outcomes are scored ENS and shortage hours above 1e-6 MWh. Report paired policy minus ranked differences within schedule and raw seed results. Secondary outcomes include the three higher thresholds, episode count and duration, peak, margin and terminal sensitivity. Average both schedules within each seed before computing descriptive means and 95% percentile bootstrap intervals over eight weather blocks (20000 draws, RNG seed 234). Report the worst seed for each primary endpoint. No controller must win. This is a sizing study only.

Run from repository root with a single writer and the GT-233 dependencies.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python development/gt234/campaign.py
```

Checkpoints and local traces remain in cache233 by seed. Summaries go to cache234. Rerunning validates MPC checkpoints and repeats ranked paths. Preserve first-run timings separately.

## Eight-seed results

Mean annual differences from ranked dispatch, with 95% weather-block percentile intervals in brackets. Both schedules receive equal weight within a seed.

| Policy | ENS (MWh) | Hours above 1e-6 MWh | Hours above 1 MWh |
|---|---:|---:|---:|
| Refined | −53.15 [−62.84, −42.79] | +22.94 [19.63, 25.88] | −2.38 [−4.63, −0.25] |
| Adaptive | −44.45 [−54.18, −34.69] | +15.31 [12.69, 18.44] | −3.50 [−5.75, −1.75] |

Both policies reduced ENS and increased primary shortage hours on all eight schedule-averaged seeds. Refined increased hours above 1 MWh by two on seed 45917 despite the mean reduction. Small samples and synthetic plant assumptions limit generalization. Counts represent hours, not customer interruptions.

The 48 paths cover 455,040 hours including warm-up. No thermal margin excursions occurred. Local hourly exports were reconciled using `python development/gt234/reconcile.py`. Regenerate them before repeating this check. The repository stores [path summaries](campaign.csv), [paired differences](paired.csv) and [block estimates](summary.csv). Run `python -m pytest tests/test_gt234_campaign.py` to reproduce the analysis from summaries. In summary.csv max_seed identifies the largest signed difference, with ties assigned to the first seed.

Compute interruptions required resuming the first eight adaptive paths. Completed summaries were preserved. Wall time, checkpoint cost and write counts for resumed jobs reflect only the final invocation. Do not compare them as full-run costs.
