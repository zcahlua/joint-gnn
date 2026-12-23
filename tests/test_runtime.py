"""File integrity, table construction, and model-free orchestration tests."""
from __future__ import annotations

import importlib.util
import random
import sys
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from jointgnn import e4
from jointgnn.archive import verify_results
from jointgnn.audit import structure_info, verify_one, verify_selection, verify_timing, verify_traces
from jointgnn.graphs import sample
from jointgnn.io import (ROOT, atomic, checked, config, csv_file, csv_rows, get, identify, publish,
                         put, run_directory, run_session)
from jointgnn.metrics import score_row
from jointgnn.plans import (LEARNED, METHODS, REGIMES, Unit, fit_key,
                            fixed_word, seed_for, target)
from jointgnn.report import collect, summarize
from jointgnn.stages import e4_validity
from jointgnn.zinc import EXPECTED, audit_input, metadata_path, prepare, valid_export


class Runtime(unittest.TestCase):
    def test_run_lock_and_integrity(self):
        with TemporaryDirectory() as td:
            cfg, scope = config()
            frozen = identify(cfg, scope)
            base = run_directory(td, frozen)
            with run_session(base, frozen, "test"):
                with self.assertRaises(RuntimeError):
                    with run_session(base, frozen, "second writer"):
                        pass
            with self.assertRaises(ValueError):
                with run_session(base, dict(frozen, code_sha256="other"), "changed"):
                    pass
            put(base / "data.json", {"a": 1})
            publish(base, "result.json", ["data.json"], value=1)
            self.assertEqual(checked(base, "result.json")["value"], 1)
            with self.assertRaises(InterruptedError):
                with atomic(base / "data.json") as f:
                    f.write("never published")
                    raise InterruptedError
            self.assertEqual(get(base / "data.json")["a"], 1)
            put(base / "data.json", {"a": 2})
            with self.assertRaises(ValueError):
                checked(base, "result.json")

    def test_smoke_isolation_and_partial_archive(self):
        with TemporaryDirectory() as td:
            full, tag = config()
            small, st = config(smoke=True)
            fid, sid = identify(full,tag), identify(small,st)
            out = run_directory(td, sid)
            self.assertNotEqual(out, run_directory(td, fid))
            with run_session(out, sid, "test"):
                result = summarize(out, sid)
                self.assertEqual(result["status"], "incomplete")
                self.assertIn("uniform-k2-s0/train", result["missing"])
                (out / "best.pt").write_bytes(b"fixture")
                archive = collect(out, sid)
            self.assertEqual(verify_results(archive)["status"], "incomplete")
            with zipfile.ZipFile(archive) as z:
                self.assertNotIn("best.pt", z.namelist())
                self.assertIn("report/status.json", z.namelist())
                self.assertIn("SHA256SUMS", z.namelist())
            with zipfile.ZipFile(archive, "a") as z:
                z.writestr("unexpected.txt", "altered")
            with self.assertRaises(ValueError):
                verify_results(archive)

    def test_data_provenance_and_offline_boundary(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            dest = root / "data.jsonl"
            with self.assertRaises(FileNotFoundError):
                prepare(root / "missing", dest)
            (root / "unrelated").write_text("keep")
            with self.assertRaises(FileExistsError):
                prepare(root, dest, download=True)
            dest.write_bytes(e4._toy_data())
            profile = audit_input(dest)
            self.assertEqual(profile["invalid"], 1)
            self.assertFalse(profile["official_sizes"])
            put(metadata_path(dest), dict(sha256="wrong", counts=profile["counts"]))
            with self.assertRaises(ValueError):
                audit_input(dest)

    def test_an_edited_default_cannot_claim_paper_scope(self):
        spec,_ = config()
        spec["neural"]["epochs"] = 1
        with patch("jointgnn.io.get",return_value=spec), self.assertRaises(ValueError):
            config()

    def test_export_provenance_requires_complete_declaration(self):
        base = dict(sha256="0"*64, counts=EXPECTED)
        self.assertFalse(valid_export(base))
        info = dict(base, source="torch_geometric.datasets.ZINC", subset=True,
                    python="3.11",torch="2.6",pyg="2.7",created="fixture",
                    processed_sha256={k:"a"*64 for k in EXPECTED})
        self.assertTrue(valid_export(info))
        for updates in (dict(source="external"),dict(subset=False),dict(pyg=""),
                        dict(processed_sha256={"train":"0"*64})):
            self.assertFalse(valid_export(dict(info,**updates)))

    def test_custom_config_requires_distinct_namespace(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            spec, _ = config()
            spec["neural"]["epochs"] = 1
            put(p,spec)
            info = identify(*config(p))
            self.assertTrue(run_directory(td, info).name.startswith("custom-"))
            spec["neural"]["typo"] = 1
            put(p,spec)
            with self.assertRaises(ValueError):
                config(p)

    def test_recompute_scores_and_calls_from_logged_predictions(self):
        from jointgnn.plans import Panel
        z = sample(3,(2,))
        unit, p = Unit("uniform", 1, 0), Panel(3)
        P, L, _, _ = structure_info(z.g)
        raw = dict(score_row("WFW","WFW","000",z,2,1),
                   logits=[-1.]*4, labels=z.labels, queries=z.queries, decision_batch_ms=[.2]*3,
                   batch=2, decision_ms_per_graph=.3, pairs=P, witnesses_per_round=L, joint_witnesses=L)
        verify_one(raw,z,p,unit,"early",None)
        for field,wrong in (("calls",0), ("correct",4), ("joint_witnesses",0), ("labels",[0]*4),
                            ("logits",[float("nan")]*4), ("blocked","010")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_one({**raw,field:wrong},z,p,unit,"early",None)

    def test_invalid_e4_cannot_claim_complete(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            csv_file(root / "E4_panels.csv", [dict(eligible=0, split="test", validation_word="",
                                                     validation_word_test="")]*25)
            source = dict(official_sizes=False, invalid=8, source="external_jsonl")
            flags = e4_validity(source,root,dict(bootstrap_status="protocol"),False)
            self.assertGreaterEqual(len(flags), 5)


@contextmanager
def offline_modules():
    """Load only the Python orchestration around mocked numerical entry points.

    No real torch module, trained weights or neural outputs are used.
    """
    placeholder = ModuleType("torch")
    placeholder.no_grad = lambda: lambda target: target
    dummy = ModuleType("jointgnn.neural")
    for name in ("graph_losses","labels_from_words","new_models","objective","rollout","sync"):
        setattr(dummy, name, lambda *a, **k: None)
    batch = ModuleType("jointgnn.batch")
    batch.pack = None

    def load(name):
        spec = importlib.util.spec_from_file_location("jointgnn."+name, ROOT / "jointgnn" / (name+".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    with patch.dict(sys.modules, {"torch": placeholder, "jointgnn.batch": batch,
                                 "jointgnn.neural": dummy}):
        tr = load("train")
        ev = load("evaluate")
        tm = load("timing")
        yield tr, ev, tm


class MockedFlow(unittest.TestCase):
    """Exercise actual selection, evaluation bookkeeping and aggregation on artificial rows."""
    def test_full_reporting_path_on_fixtures(self):
        with TemporaryDirectory() as td, offline_modules() as (tr, ev, tm):
            cfg, tag = config(smoke=True)
            n = cfg["neural"]
            n.update(val_D=4, slacks=[0], variants=[], extrapolate=[])
            n["timing_repeats"] = 1
            identity = identify(cfg, tag)
            parent = Path(td)
            unit = Unit("uniform",2,0)
            root = parent / "units" / unit.key
            root.mkdir(parents=True)
            # A tiny artificial fixture. No true fitting or validation selection is performed.
            rates = dict(val_correct=6, val_edges=12, val_acc=.5, active_wall_s=1., epochs=1,
                         batches=1, train_draws=1, selection_s=1.)
            def fake_fit(root_, cfg_, unit_, regime, method, slots, *args):
                key = fit_key(regime, method, slots)
                folder = root_ / "fits" / key
                put(folder / "best.pt", {"fixture": True})
                return publish(folder, "done.json", ["best.pt"], fit=key, executor_parameters=1,
                               router_parameters=0, best_epoch=1, **rates)
            tr.progress = ev.progress = tm.progress = lambda *args: None
            tr.fit = fake_fit
            tr.fitted = ev.fitted = tm.fitted = lambda *args: (None,None)
            tr.validate = lambda *args: rates
            tr.train_depths = lambda *args: (4,)
            tr.population = lambda *args: [None]
            screen = tr.train_unit(root, n, unit, "fixture", screen=True)
            self.assertEqual(screen["fits"], 7)
            self.assertEqual(len(csv_rows(root / "screen/frozen_validation.csv")), len(METHODS))
            self.assertFalse((root / "training.json").exists())
            tr.train_unit(root, n, unit, "fixture")
            self.assertEqual(get(root / "selection.json")["frozen"]["suffix"], [1,2])

            def fake_score(exe, policy, u, panel, cfg_, method, slots, items, certs, device,
                           override=None, check_permutation=False):
                rng = random.Random(seed_for("random-test",u.key,panel.key))
                rows = []
                for z in items:
                    ideal = target(z.D,z.A)
                    w = override or fixed_word(method if method not in LEARNED else "early",panel,
                                  u.k,A=z.A,slots=slots,d0=cfg_["val_D"]-1,rng=rng)
                    p, l, _, _ = structure_info(z.g)
                    record = dict(score_row(w,w,"0"*len(w),z,2,u.k,endpoint=method=="joint"),
                                  numerical_alert=0, labels=z.labels, queries=z.queries, logits=[-1.]*4,
                                  batch=1, pairs=p, witnesses_per_round=l, joint_witnesses=l*w.count("F"),
                                  decision_batch_ms=[1.]*len(w), decision_ms_per_graph=len(w))
                    if method in LEARNED:
                        teacher = SimpleNamespace(requested=[ideal],blocked=["0"*len(w)])
                        ev.details(record,teacher,z,panel,method,0)
                    rows.append(record)
                eq = [dict(sample=r["sample"], original=r["executed"], relabelled=r["executed"],
                           max_logit_change=0., changed_predictions=0, changed_schedule=0)
                      for r in rows] if check_permutation else []
                return rows, eq
            ev.score = fake_score
            ev.build_structure = lambda _: None
            ev.reference = lambda items,panel,unit,_: dict(k=unit.k, slack=panel.slack, fixture=True)
            ev.evaluate_unit(root, n, unit, "fixture")
            def fake_time(exe,policy,u,panel,cfg_,method,slots,items,device):
                item = items[0]
                p,l,_,_ = structure_info(item.g)
                w = ("F" if method=="joint" else "W")*panel.rounds
                r = dict(rep=0,sample=item.key,word=w,pairs=p,calls=w.count("F"),rejected=0,
                         graph_rounds=len(w),linear_macs=1,marginal_witnesses=l*len(w),
                         joint_witnesses=l*w.count("F"),peak_allocated_bytes=2,extra_allocated_bytes=1,
                         preprocess_ms=1.,inference_ms=2.,combined_ms=3.)
                m = dict(repeats=1,warmups=1,batch=1,distinct_graphs=1,peak_allocated_bytes=2,
                         extra_allocated_bytes=1)
                for k in ("preprocess_ms","inference_ms","combined_ms"):
                    m[k+"_median"] = m[k+"_p95"] = r[k]
                for k in ("linear_macs","marginal_witnesses","joint_witnesses","calls","rejected"):
                    m["mean_"+k] = r[k]
                return [r],m
            tm.profile = fake_time
            tm.time_unit(root, n, unit, "fixture")
            result = summarize(parent, identity)
            self.assertEqual(result["missing"], ["e1", "e4"])
            self.assertEqual(len(csv_rows(parent / "report/table2.csv")), len(REGIMES)*len(METHODS))
            self.assertEqual(len(csv_rows(parent / "report/paired_summary.csv")), 8)
            self.assertEqual(len(csv_rows(parent / "report/theory_only.csv")), 1)
            self.assertEqual(len(csv_rows(parent / "report/hindsight_only.csv")), 1)
            self.assertFalse((parent / "report/table3.csv").exists())
            # Direct semantic checks must reject even well-formed CSV files with missing evidence.
            from jointgnn.plans import Panel
            panel = Panel(5)
            tf = root / "timing" / panel.key
            tt = {(r["regime"],r["method"]):r for r in csv_rows(tf/"summary.csv")}
            csv_file(tf/"passes.csv",csv_rows(tf/"passes.csv")[1:])
            with self.assertRaisesRegex(ValueError, "timing groups"):
                verify_timing(tf,unit,panel,n,tt)
            ef = root / "evaluation" / panel.key
            csv_file(ef/"permutations.csv",csv_rows(ef/"permutations.csv")[1:])
            with self.assertRaisesRegex(ValueError, "permutation grid"):
                verify_traces(root,ef,n,unit,panel,csv_rows(ef/"summary.csv"),csv_rows(ef/"graphs.csv"))
            choices = csv_rows(root/"selection.csv")
            choices[0].update(val_edges=4,val_correct=2)
            csv_file(root/"selection.csv",choices)
            with self.assertRaisesRegex(ValueError, "denominator"):
                verify_selection(root,n,unit)

    def test_selection_uses_correct_tie_and_winner(self):
        with TemporaryDirectory() as td, offline_modules() as (tr, ev, tm):
            n = dict(config(smoke=True)[0]["neural"], val_D=5)
            u = Unit("uniform",1,0)
            root = Path(td)
            def data(s):
                return dict(val_acc=s/4, val_correct=s, val_edges=4, active_wall_s=1.,
                            train_draws=1,batches=1,epochs=1)
            records = {fit_key("refit","selected",(i,)):data(s)
                       for i,s in enumerate((2,3,4,4),1)}
            tr.fitted = lambda *args: (None,None)
            tr.validate = lambda *args: data({1:1,2:4,3:3,4:4}[args[5][0]])
            selected = tr.select(root,n,u,records,[None],"fixture")
            self.assertEqual(selected["frozen"]["suffix"], [2])
            self.assertEqual(selected["refit"]["suffix"], [3])
