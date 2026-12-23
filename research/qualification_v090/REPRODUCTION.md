# Reproduction guide

From repository root, install the package with test dependencies. The GT-231J solver reference environment is Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Numba 0.68.1 and pytest 8.3.5. Historical CI uses the separate Python 3.10 constraints. Exact solver reproducibility on other environments is not established.

```sh
python -m pip install -e '.[test]'
python tools/release_integrity.py
python -m pytest -q
python tools/audit_public_evidence.py
python tools/audit_annual_panel.py
```

To generate fresh annual paths (computationally expensive; use a clean checkout and keep generated cache outside publication):

```sh
python development/gt228/run.py --annual 45900 45901 45902 45903 --workers 2
```

The runner uses deterministic seeds, per-hour scenario generation, and frozen policies; replay is not part of routine CI. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. The source-level independent audit is development/gt229/audit.py, and storage closure is development/gt230/annual_closure.py. Run the audit separately for each seed with cache input, and compare the produced summary against the archived per-seed results. Historical development scripts also include archive assembly helpers whose original private payloads are not provided; these are not required for fresh annual generation. The archived aggregate audit and fresh solver replay are distinct verification scopes.
