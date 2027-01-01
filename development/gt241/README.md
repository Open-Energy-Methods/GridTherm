# GT-241 · Observation sensitivity and switching errors

This post hoc analysis reuses the [GT-234](../gt234/) seeds and a previously studied transformer. The [scientific report](../../research/paper/) separates these experiments.

## Dispatch

[matched.csv](matched.csv) holds the 16 additional ranked paths. The mode column identifies the **dispatch rule**. In this file alone the ranked observer is enabled (mode 2 in the thermal kernel, 2 K observation allowance, unchanged 1 K constraint margin). In GT-234 ranked dispatch uses mode 0. Both use the same common inputs and two latency schedules per seed. The simulated sensor includes a hypothetical winding gradient estimate. The comparison still mixes planning, reserve and storage rules. It does not isolate a causal effect of optimisation.

Run the following from the repository root in the [research environment](../../research/v1.md). Use one BLAS and OpenMP thread per worker and enable Python assertions.

```sh
python development/gt241/analyse.py
python -m pytest -q tests/test_gt234_campaign.py tests/test_gt241.py
python development/gt241/replay.py
```

The first command compares archived summaries by seed and schedule. It recomputes the signed winding errors, verifies both figures' data and prints annual changes and leave-one-year-out ranges. The tests also check the original bootstrap estimates and their transcription in Table 1.

The last command runs 32 full ranked paths, using up to three workers and temporary directories. It checks both references against their saved non-timing columns with absolute tolerance 1e-7. It leaves GT-233 checkpoints untouched. Run the separate GT-234 campaign in a fresh checkout for a full MPC simulation. Earlier checkpoints may fail the source fingerprint check after the runner change. This revision uses the archived 32 MPC summaries.

Annual changes subtract the observer-enabled ranked path. The two schedules receive equal weight within each year. Inventory sensitivity adds 0.95 times starting minus ending stored MWh to scored ENS. The CSV field lole is a realised count above 1e-6 MWh. It is not a population expectation.

## Thermal error direction

[switches.csv](switches.csv) separates loading O7 from unloading O8 in the [GT-239](../gt239/) interval evaluation. The switch is the first sample on the other side of 1 MVA. Each event supplies 60 overlapping one-hour forecasts whose targets fall at offsets 0 through 59 minutes. Positive errors mean the observation exceeded the point forecast. Above and below refer to the interval endpoints. The two final_on values encode alternative interpretations of O8. Neither event label enters forecast construction.

The publication's [measurement source](https://doi.org/10.3390/en17122898) and [third-party conditions](../../THIRD_PARTY_NOTICES.md) apply. The experiment cannot establish safe operating limits or the frequency of event-level failure on new assets.
