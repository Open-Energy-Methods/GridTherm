# GT-233 annual development block

Freeze before running. Seed 45905 is for development only. Cross sampled and stress delay schedules on the same sampled plant with ranked, refined and adaptive defaults. Preserve annual generator blackouts. Run 720 warm-up and 8760 scored hours. Primary endpoints are scored ENS and hours above 1e-6 MWh. Report 0.01, 0.1 and 1 MWh counts, peak, longest consecutive primary shortage, thermal margin, terminal energy sensitivity, solver tags and timing. Require all six paths, physical replay and exact non-timing restart agreement. Retain all failures and never substitute seeds. No policy ranking generalizes from one realization.

## Reproduction

From a clean checkout with research dependencies, use an empty cache233 directory for comparable timings. The development run used six processes, Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and Numba 0.68.1.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python development/gt233/annual.py > /tmp/annual.csv
python development/gt233/compare.py
```

Compare the fresh output with the archived annual.csv excluding timing fields. The second command reads the archived summary. Hourly traces and checkpoints are generated locally under cache233/45905. Rerunning in place resumes validated MPC checkpoints. Timings and write counts then cover only that invocation. Use one writer per directory.

The paired.csv columns are policy minus ranked within the same schedule. ENS, peak hourly shortfall and SOC use MWh. The credited_all sensitivity subtracts deliverable terminal energy from ENS over all 9480 hours. Margin is the smaller scored headroom to 94 °C oil and 109 °C winding. Episode counts use consecutive scored hours above 1e-6 MWh. Tags cover all hours and include recorded repairs and shortened horizons. Internal solver retries are unavailable. The legacy shortened field counts exact tags only.

wall_s includes checkpoint writes and recovery. audit_export_s covers physical replay and local export. The recovery check loads the completed disk checkpoint, removes the last 24 records and replays those decisions with the original horizon. It tests deterministic state reconstruction without a process crash. Ranked dispatch runs in one call without checkpointing.

## Observed block

Across the two schedules refined saved 193.73–194.63 MWh versus ranked but added 26–29 primary shortage hours. Adaptive saved 169.83–170.60 MWh and added 19–20 hours. Above 1 MWh, refined and adaptive reduced counts by two and three hours respectively. The schedules share one weather realization. The combined dispatch, restart, audit and export cost was 4.20 worker-hours. Eight similar blocks would cost approximately 33.6 worker-hours before setup.
