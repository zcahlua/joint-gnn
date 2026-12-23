"""Formatting fixtures only. Do not create a result directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from jointgnn.io import csv_file
from jointgnn.latex_tables import export, POLICIES, table2


def rows():
    for m, _ in POLICIES:
        sample = dict(method=m, seeds=5, panel="d12-s0-base")
        for name in ("accuracy", "all_correct", "coverage", "calls", "inference_ms_median"):
            sample.update({name: .125, name+"_sd": .05, name+"_n": 5})
        yield sample


class TableTests(unittest.TestCase):
    def test_export_gate(self):
        with TemporaryDirectory() as td:
            for scope, status, deep in (("smoke","complete",True), ("paper","incomplete",True),
                                        ("custom","complete",True), ("paper","review",True),
                                        ("paper","complete",False)):
                self.assertEqual(export(Path(td), dict(scope=scope,status=status,deep_checks=deep)), [])
                self.assertFalse((Path(td) / "tex").exists())

    def test_reject_missing_methods_or_seeds(self):
        samples = list(rows())
        with self.assertRaises(ValueError):
            table2(samples[:-1], "formatting fixture")
        samples[0]["seeds"] = 4
        with self.assertRaises(ValueError):
            table2(samples, "formatting fixture")

    def test_booktabs_fragments(self):
        with TemporaryDirectory() as td:
            out = Path(td)
            csv_file(out / "table1.csv", [dict(check=key,graphs=1,comparisons=1,violations=0,unresolved=0)
                       for key in ("schedule","recovery","decoder")])
            csv_file(out / "table2.csv", [dict(row,track=t,k=k,regime=regime)
                       for t,k in (("uniform",1),("uniform",2),("gap",2))
                       for regime in ("frozen","refit") for row in rows()])
            csv_file(out / "table3.csv", [dict(split=s,eligible=1,empty=0,
                       mean_graph_optimum=.25,shared_optimum=.125,delta=.125,validation_word_test=.125)
                       for s in ("val","test")])
            files = export(out,dict(status="complete",scope="paper",deep_checks=True,primary="d12-s0-base"))
            self.assertEqual(len(files),8)
            for name in files:
                body = (out / "tex" / name).read_text(encoding="utf8")
                self.assertEqual(body.count("{"), body.count("}"))
                self.assertEqual(body.count(r"\begin{tabular*}"),1)
                if name.startswith("table2"):
                    self.assertIn(r"$12.5\pm5.0$",body)
                    self.assertEqual(body.count(r"\\"),len(POLICIES)+1)
