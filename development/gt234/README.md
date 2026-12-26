# GT-234 prospective synthetic panel

Freeze eight odd seeds 45907 through 45921 inclusive in steps of two so the GT-227 verifier regenerates the sampled plant. Exclude all pilot seeds. Cross both latency schedules with all three unmodified GT-233 controllers. Retain all six paths per seed, no substitutions. Stop inference on any missing or invalid path. Preserve the GT-233 scoring, physical and restart checks.

Primary outcomes are scored ENS and shortage hours above 1e-6 MWh. Report paired policy minus ranked differences within schedule and raw seed results. Secondary outcomes include the three higher thresholds, episode count and duration, peak, margin and terminal sensitivity. Average both schedules within each seed before computing descriptive means and 95% percentile bootstrap intervals over eight weather blocks (20000 draws, RNG seed 234). Report the worst seed for each primary endpoint. No controller must win. This is a sizing study only.

Run from repository root with a single writer and the GT-233 dependencies.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python development/gt234/campaign.py
```

Checkpoints and local traces remain in cache233 by seed. Summaries go to cache234. Rerunning validates MPC checkpoints and repeats ranked paths. Preserve first-run timings separately.
