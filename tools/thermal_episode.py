"""Local post-freeze comparison for one regular, single-regime episode."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy
from statistics import fmean

score = runpy.run_path(str(Path(__file__).with_name("thermal_scores.py")))["score"]


def evaluate(raw, meta):
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("unexpected CSV bytes")
    for field in ("analysis_allowed", "lineage_reviewed", "untouched", "protocol_frozen"):
        if meta[field] is not True:
            raise ValueError(field)
    for field in ("asset", "source", "calibration", "location", "protocol", "rights"):
        if not isinstance(meta[field], str) or not meta[field].strip():
            raise ValueError(field)
    step = meta["step_s"]
    if type(step) is not int or step <= 0:
        raise ValueError("invalid cadence")
    reader = csv.reader(raw.decode("utf-8-sig").splitlines(), strict=True)
    expected = ["elapsed_s", "ambient_c", "load_pu", "cooling", "tap", "observed_c",
                "model_c", "lower_c", "upper_c", "baseline_c"]
    if next(reader, None) != expected:
        raise ValueError("unexpected columns")
    rows = list(reader)
    if len(rows) < 3 or any(len(r) != len(expected) for r in rows):
        raise ValueError("need initialization and at least two scored rows")
    times = []
    values = []
    for r in rows:
        times.append(int(r[0]))
        if not all(s.strip() for s in r[3:5]) or r[3:5] != rows[0][3:5]:
            raise ValueError("split at cooling or tap changes")
        numbers = list(map(float, r[1:3] + r[5:]))
        if not all(map(math.isfinite, numbers)) or numbers[1] < 0 or numbers[4] > numbers[5]:
            raise ValueError("invalid measurements or bounds")
        values.append(numbers)
    if any(b-a != step for a, b in zip(times, times[1:])):
        raise ValueError("cadence mismatch")
    _, _, obs, pred, lo, hi, base = zip(*values)
    report = score(meta["channel"], times[1:], obs[1:], pred[1:], lo[1:], hi[1:])
    for name, reference in (("persistence", obs[:-1]), ("baseline", base[1:])):
        errors = [p-y for p, y in zip(reference, obs[1:])]
        report[name + "_mae_c"] = fmean(map(abs, errors))
        report[name + "_bias_c"] = fmean(errors)
        report["mae_minus_" + name + "_c"] = report["mae_c"] - report[name + "_mae_c"]
    report["sha256"] = meta["sha256"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.csv.read_bytes(), json.loads(args.metadata.read_bytes())),
                     allow_nan=False, indent=2))
