# Paired latency timing pilot for 0.9.2

Run from the checkout root with the research dependencies installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python development/gt232/pilot.py > /tmp/gt232.csv
```

This exploratory run uses development seed 45899 and day index 200. Exclude this seed from confirmation. Each controller starts empty and runs 24 warm-up hours and 72 scored hours. The six paths share one synthetic weather and outage realization. Only the delay and missingness schedule varies. Both schedules include a common 12-hour blackout starting five hours into scoring. The sampled plant, initial offsets, bias and noise stay fixed. Stress here refers only to the delay generator. The historical annual study varied additional plant parameters.

The runner checks input digests before and after each simulation, replays electrical and thermal states with the GT-227 verifier and checks MPC bus allocations independently. Any failed path aborts the panel. The ranked adapter follows GT-228. No annual cache is accessed. The archived CSV contains summaries, so verifying hourly states again requires rerunning the script.

ENS and peak hourly shortfall are in MWh. Counts use strict thresholds of 1e-6, 0.01, 0.1 and 1 MWh in that order. SOC is in MWh and temperature in degrees Celsius. Missing and delayed counts cover both transformer channels including warm-up. Repairs count hours with repair tags. The legacy shortened field counts only exact shortened tags. Internal solver retries are unavailable from these summaries.

The three-worker run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Numba 0.68.1. Use wall_s for timing. It includes dispatch, possible compilation and frame construction, excluding input generation, independent verification and checkpoints. The legacy seconds field is zero for ranked. Timing varies with worker contention and compilation.

## Timing decision

All six paths had zero ENS and zero thermal margin excursions. The two schedules had 51 and 61 missing channel readings out of 192. This window provides no evidence of a reliability advantage. The six measured durations sum to 135.85 worker-seconds. Scaling by 8 × 9480 / 96 gives about 29.8 worker-hours for 48 paths. This is a linear planning estimate with unknown seasonal variation.

Before launching the full panel, freeze the protocol and time one complete annual block with checkpoint writes, restart checks, solver diagnostics and audit costs. Preserve the same plant across schedules when estimating a latency effect. Report combined plant stress separately.
