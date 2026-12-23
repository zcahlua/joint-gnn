"""Verify a returned results ZIP without extraction or deserializing model checkpoints."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

from .io import sha


def verify_results(path):
    path = Path(path)
    sidecar = path.with_suffix(".zip.sha256")
    if sidecar.is_file() and sha(path) != sidecar.read_text(encoding="utf8").split()[0]:
        raise ValueError("Returned archive checksum does not match its sidecar.")
    with zipfile.ZipFile(path) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or "SHA256SUMS" not in names:
            raise ValueError("Missing manifest or duplicate archive member.")
        expected = set()
        for line in bundle.read("SHA256SUMS").decode("utf8").splitlines():
            digest, name = line.split("  ",1)
            ref = PurePosixPath(name)
            if ref.is_absolute() or ".." in ref.parts or name in expected:
                raise ValueError(f"Invalid archive member {name}")
            h = hashlib.sha256()
            with bundle.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"Corrupt archive member {name}")
            expected.add(name)
        if set(names) != expected | {"SHA256SUMS"}:
            raise ValueError("Unlisted files in archive")
        status = json.loads(bundle.read("report/status.json"))
        protocol = json.loads(bundle.read("protocol.json"))
        if status["run_id"] != protocol["run_id"] or status["scope"] != protocol["scope"]:
            raise ValueError("Protocol/report mismatch")
        return dict(files=len(expected), scope=status["scope"], status=status["status"],
                    fits=status["fits"], expected_fits=status["expected_fits"],
                    missing=status["missing"], review=status["review"], sidecar=sidecar.is_file())
