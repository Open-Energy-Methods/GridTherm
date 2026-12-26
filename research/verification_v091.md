# GridTherm 0.9.1 reproducibility checks

The reference numerical results belong to [v0.9.0](https://github.com/Open-Energy-Methods/GridTherm/tree/v0.9.0). No controller tuning or changes to the archived comparison are included. See the [gap analysis](ROADMAP_v1.md).

## Migration

Preserve previous runs in a separate directory. Use a fresh checkout with an empty cache228 directory. Never generate a sidecar retroactively for an old file. For byte-exact historical work use the matching code tag and original inputs. Do not mix earlier partial checkpoints with new runs. Avoid concurrent writers for the same job. Reuse requires the same source, generated arrays, topology, sensor regime, warm-up, policy, seed, runtime versions and tracked thread settings.

The GT-228 runner and the GT-229 physical audit in cache mode check the same identity. For a result called X.csv.gz the completion marker is X.csv.gz.json. It records the identity, compressed-byte SHA-256, schema, ordered columns and row count. The reader checks the payload it actually parses. A missing marker, stale identity, invalid digest or malformed chronology blocks reuse. The runner replaces each file atomically and commits the marker last. If interrupted between writes, move the incomplete pair aside before regeneration. Partial checkpoints contain a separate row digest. These checks detect stale files and accidental changes. They cannot authenticate a malicious writer who controls the files and the hashes.

## Verification

Run the following from the repository root in an environment installed using the README. Use ordinary Python for historical public evidence and physical replay because their internal checks depend on assertions. The annual aggregate audit also supports optimized Python.

```sh
python tools/release_integrity.py
python tools/audit_public_evidence.py
python tools/audit_annual_panel.py
python -O tools/audit_annual_panel.py
python tools/audit_shortage_thresholds.py
python -m pytest -q
python -m pip install build
python tools/check_distributions.py
```

The distribution check requires package-index access. It builds a source distribution and wheel, installs each in a separate fresh environment outside the checkout, checks dependencies, runs an eight-hour adaptive replay and prints the resolved packages. The installed package provides models. Historical evidence and study scripts are accessed from the checkout. The original Python 3.10 CI matrix and separate Python 3.12 smoke checks cover different scopes.

The release manifest covers every tracked path except itself. The test compares paths with Git when a checkout is available. The v0.9.0 manifest still checks the original files via research/frozen_v090. Archived files ending in .snapshot are evidence only. New scenarios may produce different controller rankings. Direction of the historical trade-off is tested only as a regression of the archived panel.

See [measurement intake](measurement_intake_v091.md) for the independent validation boundary.
