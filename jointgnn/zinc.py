"""Explicit PyG ZINC subset export. Normal E4 code requires no PyG or network access."""
from __future__ import annotations

import platform
from collections import Counter
from pathlib import Path

from .e4_score import parse, parse_row
from .io import atomic, encode, get, progress, put, sha, utc

EXPECTED = {"train": 10_000, "val": 1_000, "test": 1_000}


def metadata_path(path):
    return path.with_suffix(path.suffix + ".source.json")


def valid_export(info):
    """Validate this exporter's declaration. A local receipt cannot authenticate an upstream cache."""
    if not isinstance(info, dict) or info.get("source") != "torch_geometric.datasets.ZINC":
        return False
    if info.get("subset") is not True or info.get("counts") != EXPECTED:
        return False
    if any(not isinstance(info.get(k), str) or not info[k].strip()
           for k in ("created", "python", "torch", "pyg")):
        return False
    hashes = info.get("processed_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(EXPECTED):
        return False
    return all(isinstance(v, str) and len(v) == 64 and set(v) <= set("0123456789abcdef")
               for v in [info.get("sha256"), *hashes.values()])


def audit_input(path):
    path = Path(path)
    digest = sha(path)
    records = parse(path.read_bytes())
    sizes = dict(Counter(row.split for row in records))
    invalid = sum(bool(row.issue) for row in records)
    source = metadata_path(path)
    info = get(source) if source.exists() else None
    if info is not None and (not isinstance(info, dict) or info.get("sha256") != digest
                             or info.get("counts") != sizes):
        raise ValueError("normalized data no longer match the export receipt")
    return dict(sha256=digest, counts=sizes, invalid=invalid, official_sizes=sizes == EXPECTED,
                source="pyg_zinc_subset" if valid_export(info) else "external_jsonl",
                export=info if valid_export(info) else None)


def convert_one(data, split, i):
    if (data.num_nodes is None or data.edge_index.ndim != 2 or data.edge_index.size(0) != 2
            or data.edge_attr is None or data.edge_attr.numel() != data.edge_index.size(1)
            or data.edge_attr.ndim not in (1, 2)
            or (data.edge_attr.ndim == 2 and data.edge_attr.size(1) != 1)):
        raise ValueError(f"unexpected PyG schema for {split}[{i}]")
    u, v = data.edge_index.cpu().tolist()
    labels = data.edge_attr.cpu().reshape(-1).tolist()
    row = dict(id=f"{split}-{i:05d}", split=split, n=int(data.num_nodes),
               edges=list(map(list, zip(u, v, labels))))
    raw = encode(row)
    checked = parse_row(i+1, raw)
    if checked.issue:
        raise ValueError(f"{split}[{i}]: {checked.issue}")
    return raw


def prepare(root, path, *, download=False):
    path, root = Path(path).resolve(), Path(root).resolve()
    if path.exists():
        receipt = audit_input(path)
        if not receipt["export"] or not receipt["official_sizes"] or receipt["invalid"]:
            raise FileExistsError("Provide a new --data filename. Existing JSONL left intact.")
        progress(f"Verified previous ZINC export {receipt['sha256']}")
        return receipt
    if metadata_path(path).exists():
        raise FileExistsError("Orphan export receipt. Use a fresh --data path.")
    processed = {split: root / "subset" / "processed" / f"{split}.pt" for split in EXPECTED}
    source_files = [root / "raw" / f"{split}.{ext}" for split in EXPECTED for ext in ("pickle", "index")]
    if download:
        # PyG's downloader can replace its raw directory. It is only used in a fresh cache.
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("--download requires a new or empty dedicated --pyg-root")
    elif not (all(p.is_file() for p in processed.values()) or all(p.is_file() for p in source_files)):
        raise FileNotFoundError("Expected trusted PyG subset/processed/*.pt or all raw files under "
                                "--pyg-root. No network request was made. See docs/SERVER.md.")
    import torch
    import torch_geometric as pyg
    from torch_geometric.data import InMemoryDataset
    from torch_geometric.datasets import ZINC

    class OfflineZINC(ZINC):
        def download(self):
            raise RuntimeError("Offline mode. The local PyG raw cache is incomplete.")

    if download:
        progress("Using PyG's ZINC downloader in a dedicated empty directory")
        ZINC(root=str(root), subset=True, split="train")
    elif not all(p.is_file() for p in processed.values()):
        if any(p.exists() for p in processed.values()):
            raise FileExistsError("Partial subset cache. Use a separate complete cache.")
        OfflineZINC(root=str(root), subset=True, split="train")

    counts = {}
    hashes = {s: sha(f) for s, f in processed.items()}
    with atomic(path) as stream:
        for split, size in EXPECTED.items():
            dataset = InMemoryDataset()
            dataset.load(str(processed[split]))
            if len(dataset) != size:
                raise ValueError(f"wrong subset size for {split}: {len(dataset)} != {size}")
            for i in range(size):
                stream.write(convert_one(dataset[i], split, i) + "\n")
            counts[split] = size
            progress(f"Exported {size} {split} graphs")
    put(metadata_path(path), dict(source="torch_geometric.datasets.ZINC", subset=True,
        created=utc(), python=platform.python_version(), torch=str(torch.__version__),
        pyg=str(pyg.__version__), sha256=sha(path), counts=counts, processed_sha256=hashes))
    return audit_input(path)
