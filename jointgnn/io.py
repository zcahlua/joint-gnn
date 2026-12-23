"""Portable experiment identity, atomic outputs, and evidence checks."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .plans import TOPOLOGIES

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIGEST = "97dc493e5cd2c9dde988a2f0a85797446d65c3983e3f61f1fef7daefb1f093db"


def utc():
    return datetime.now(timezone.utc).isoformat()


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def sha(path):
    acc = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            acc.update(chunk)
    return acc.hexdigest()


def get(path):
    with Path(path).open(encoding="utf8") as f:
        return json.load(f)


def code_sha():
    files = [ROOT / "run.py"] + sorted((ROOT / "jointgnn").glob("*.py"))
    return digest({p.relative_to(ROOT).as_posix(): sha(p) for p in files})


@contextmanager
def atomic(path, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf8", "newline": ""}
    with tempfile.NamedTemporaryFile("wb" if binary else "w", dir=path.parent,
                                     prefix="." + path.name + "-", suffix=".tmp",
                                     delete=False, **options) as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def put(path, obj):
    with atomic(path) as f:
        f.write(encode(obj) + "\n")


def history(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(encode(dict(utc=utc(), **obj)) + "\n")
        f.flush()


def csv_file(path, rows, keys=None):
    rows = list(rows)
    fields = keys or list(dict.fromkeys(k for row in rows for k in row))
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def csv_rows(path):
    with Path(path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def progress(message):
    print(f"[{utc()[:19]}Z] {message}", flush=True)


def config(file=None, *, smoke=False):
    standard = get(ROOT / "configs/paper.json")
    if digest(standard) != PAPER_DIGEST:
        raise ValueError("Default protocol has changed. Restore configs/paper.json and pass a copy via --config.")
    cfg = get(file) if file else get(ROOT / "configs/paper.json")
    if set(cfg) != set(standard) or cfg["schema"] != 1:
        raise ValueError("unknown configuration schema")
    for group in ("e1", "neural", "e4"):
        if set(cfg[group]) != set(standard[group]):
            raise ValueError(f"configuration keys must match paper.json in {group}")
    tag = "paper" if digest(cfg) == PAPER_DIGEST else "custom"
    n = cfg["neural"]
    if smoke:
        if file:
            raise ValueError("smoke uses its own fixed configuration")
        n.update(seeds=[0], val_D=6, slacks=[0, 1], extrapolate=[8],
                 variants=["leaf", "tree0"], state=16, hidden=32, message=4,
                 epochs=1, batch=4, patience=1, timing_repeats=2, timing_warmup=1)
        cfg["e4"].update(bootstrap=8)
        tag = "smoke"
    for field in ("val_D", "state", "hidden", "message", "epochs", "batch", "patience",
                  "timing_repeats", "timing_warmup"):
        if type(n[field]) is not int or n[field] < (0 if field == "timing_warmup" else 1):
            raise ValueError(field)
    if n["val_D"] < 6 or n["state"] < 3:
        raise ValueError("insufficient validation depth or state width")
    for field, low in (("seeds", 0), ("slacks", 0), ("extrapolate", n["val_D"]+2)):
        xs = n[field]
        if (not isinstance(xs, list) or any(type(v) is not int or v < low for v in xs)
                or sorted(set(xs)) != xs):
            raise ValueError(field)
    if (not n["seeds"] or max(n["seeds"]) >= 2**32 or 0 not in n["slacks"]
            or not set(n["variants"]) <= set(TOPOLOGIES)
            or len(set(n["variants"])) != len(n["variants"])):
        raise ValueError("invalid seeds, delays or topologies")
    for name in ("lr", "gradient_clip", "supervision_weight", "baseline_decay"):
        if not math.isfinite(n[name]) or n[name] <= 0:
            raise ValueError(name)
    if n["baseline_decay"] >= 1:
        raise ValueError("baseline_decay")
    return cfg, tag


def identify(cfg, tag):
    info = dict(config=cfg, scope=tag, code_sha256=code_sha())
    return dict(**info, run_id=digest(info))


def run_directory(base, identity):
    name = identity["scope"]
    if name == "custom":
        name += "-" + identity["run_id"][:12]
    return Path(base).resolve() / name


@contextmanager
def exclusive(parent):
    """One local writer per run. The OS releases the lock on process exit."""
    import fcntl
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An experiment already holds {parent}") from exc
        yield


@contextmanager
def run_session(parent, identity, action):
    with exclusive(parent):
        stamp = parent / "protocol.json"
        if stamp.exists() and get(stamp) != identity:
            raise ValueError("Code or protocol has changed. Use a fresh --out directory.")
        if not stamp.exists():
            if any(p.name != ".lock" for p in parent.iterdir()):
                raise ValueError(f"Refusing to mix outputs in {parent}")
            put(stamp, identity)
        events = parent / "events.jsonl"
        history(events, dict(action=action, state="started", python=sys.version.split()[0]))
        try:
            yield
        except BaseException as ex:
            history(events, dict(action=action, state="interrupted" if isinstance(ex, KeyboardInterrupt)
                                 else "failed", kind=type(ex).__name__, error=str(ex)[:600]))
            raise
        else:
            history(events, dict(action=action, state="ended"))


def publish(folder, stamp, names, **fields):
    files = {str(f): sha(folder / f) for f in names}
    receipt = dict(**fields, files=files, completed=utc())
    put(folder / stamp, receipt)
    return receipt


def checked(folder, stamp, *, required=True, subset=None):
    path = folder / stamp
    if not path.exists() and not required:
        return None
    doc = get(path)
    expected = doc["files"]
    for name in (expected if subset is None else subset):
        if name not in expected or sha(folder / name) != expected[name]:
            raise ValueError(f"Evidence mismatch in {folder.name}/{name}")
    return doc


def read_manifest():
    path = ROOT / "SHA256SUMS"
    if not path.exists():
        raise FileNotFoundError("No SHA256SUMS in the unpacked package")
    listed = set()
    for line in path.read_text(encoding="utf8").splitlines():
        value, name = line.split("  ", 1)
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or name in listed or sha(ROOT / p) != value:
            raise ValueError(f"Package checksum failed for {name}")
        listed.add(name)
    for folder in ("jointgnn", "tests"):
        for p in (ROOT / folder).glob("*.py"):
            if p.relative_to(ROOT).as_posix() not in listed:
                raise ValueError(f"Unexpected module {p.name}")
    return len(listed)
