"""Integrity checks for locally generated results. A digest detects accidental changes."""
import gzip
import hashlib
import io
import json
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import scipy
import numba
import llvmlite
import gridtherm


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=lambda scalar: scalar.item()).encode()


def identity(job, inputs, sensor, runner):
    d, g, tops, ambient, codes, warm = inputs
    key = hashlib.sha256()

    def add(data):
        key.update(len(data).to_bytes(8, "big"))
        key.update(data)

    add(encode([1, job, warm, platform.python_version(), platform.system(),
                platform.machine(), np.__version__, pd.__version__, scipy.__version__,
                numba.__version__, llvmlite.__version__,
                {name: os.getenv(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                     "NUMBA_NUM_THREADS", "MKL_NUM_THREADS")}]))
    package = Path(gridtherm.__file__).resolve().parent
    for source in sorted(package.rglob("*.py")):
        add(source.relative_to(package).as_posix().encode())
        add(source.read_bytes())
    add(Path(runner).read_bytes())
    add(Path(__file__).read_bytes())
    add(encode([(t.transformers, t.ties, t.failed_lines) for t in tops]))
    for arr in (d, g, ambient, codes, *sensor):
        if arr is None:
            add(b"None")
            continue
        x = np.ascontiguousarray(arr)
        require(not x.dtype.hasobject, "non-numeric cache input")
        add(encode([x.dtype.str, x.shape]))
        add(x.tobytes())
    return key.hexdigest()


def validate(frame, job, hours, warm):
    kind, event, seed, mode = job
    require(len(frame) == hours and hours > 0, "wrong row count")
    for col, value in dict(kind=kind, event=str(event), seed=seed, mode=mode,
                           regime="stress" if seed % 2 == 0 else "sampled").items():
        require(col in frame and frame[col].eq(value).all(), f"wrong {col}")
    require(np.array_equal(frame.h, np.arange(hours)), "invalid chronology")
    require(np.array_equal(frame.score, np.arange(hours) >= warm), "invalid score mask")
    numeric = ["ens", "oil", "hot", "soc", "charge", "discharge", "ctrl_hot", "ctrl_oil",
               "pre_under", "post_under", "seconds"]
    numeric += [f"{k}{i}" for i in range(1, 15) for k in ("p", "q")]
    numeric += [f"{k}{i}" for i in range(2) for k in ("curr", "k", "true_oil", "true_grad")]
    if mode != "ranked":
        numeric += [f"{k}{i}" for i in range(2) for k in
                    ("soc", "ch", "dis", "qbat", "upper_oil", "upper_grad")]
        numeric += ["balance", "vdiff", "renew_used", "demand"]
    require(set(numeric + ["over", "over_margin", "status"]) <= set(frame), "missing columns")
    require(np.isfinite(frame[numeric].to_numpy(dtype=float)).all(), "non-finite output")
    require(frame.status.notna().all() and frame.over.eq(False).all()
            and frame.over_margin.eq(False).all(), "invalid solver or thermal status")


def atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def marker(path):
    return path.with_name(path.name + ".json")


def metadata(data, key, frame):
    return dict(schema=1, fingerprint=key, sha256=hashlib.sha256(data).hexdigest(),
                rows=len(frame), columns=list(frame.columns))


def publish(path, key, frame, job, hours, warm):
    validate(frame, job, hours, warm)
    data = gzip.compress(frame.to_csv(index=False).encode(), mtime=0)
    # Commit marker last. An interruption between replacements fails closed.
    atomic(path, data)
    atomic(marker(path), encode(metadata(data, key, frame)))


def read(path, key, job, hours, warm):
    require(marker(path).is_file() and path.is_file(), f"incomplete or legacy cache: {path}")
    meta = json.loads(marker(path).read_bytes())
    data = path.read_bytes()
    require(meta.get("fingerprint") == key, f"cache identity mismatch: {path}")
    require(meta.get("sha256") == hashlib.sha256(data).hexdigest(), f"cache digest mismatch: {path}")
    frame = pd.read_csv(io.BytesIO(data), compression="gzip", dtype={"event": str})
    require(meta == metadata(data, key, frame), "invalid cache metadata")
    validate(frame, job, hours, warm)
    return frame


def checkpoint(path, key, rows):
    payload = encode(rows)
    atomic(path, gzip.compress(encode(dict(fingerprint=key, rows=rows,
                                          rows_sha256=hashlib.sha256(payload).hexdigest())), mtime=0))


def resume(path, key, job, hours, warm):
    saved = json.loads(gzip.decompress(path.read_bytes()))
    require(saved.get("fingerprint") == key, "checkpoint identity mismatch")
    rows = saved["rows"]
    require(saved.get("rows_sha256") == hashlib.sha256(encode(rows)).hexdigest(),
            "checkpoint digest mismatch")
    require(0 < len(rows) <= hours, "invalid checkpoint length")
    frame = pd.DataFrame(rows)
    kind, event, seed, mode = job
    validate(frame.assign(kind=kind, event=str(event), seed=seed,
                          regime="stress" if seed % 2 == 0 else "sampled"), job, len(rows), warm)
    return rows
