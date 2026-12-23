"""Server-only integration check with production CPU dependencies and toy graphs."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jointgnn import e4
from jointgnn.io import csv_rows
from jointgnn.zinc import convert_one


class CPUIntegration(unittest.TestCase):
    def test_unlabelled_isomorphism_multiprocessing_and_bootstrap(self):
        toy = [json.loads(x) for x in e4._toy_data().splitlines()]
        data = [dict(rec, id=f"copy-{i}-{rec['id']}") for i in range(24) for rec in toy]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "abstract.jsonl"
            source.write_text("".join(json.dumps(rec)+"\n" for rec in data), encoding="utf8")
            runs = []
            for workers in (1, 2):
                out = root / str(workers)
                runs.append(e4.run(dict(data=str(source), workers=workers, bootstrap=8, seed=9), out))
                self.assertEqual(len(csv_rows(out / "E4_panels.csv")), 25)
                self.assertGreater(runs[-1]["scored_now"], 64)
                self.assertEqual(runs[-1]["counts"]["invalid"], 24)
            self.assertEqual(runs[0]["artifacts_sha256"], runs[1]["artifacts_sha256"])
            self.assertEqual(runs[0]["table3"], runs[1]["table3"])

    def test_pyg_tensor_interface(self):
        import torch
        from types import SimpleNamespace
        data = SimpleNamespace(edge_index=torch.tensor([[0,1,1,2],[1,0,2,1]]), num_nodes=3,
                               edge_attr=torch.tensor([2,2,3,3]))
        self.assertEqual(json.loads(convert_one(data, "val", 0))["edges"][-1], [2,1,3])
        data.edge_attr = torch.tensor([[1,0],[1,0],[0,1],[0,1]])
        with self.assertRaises(ValueError):
            convert_one(data, "val", 0)
