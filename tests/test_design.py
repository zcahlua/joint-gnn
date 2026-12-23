"""Tiny graph, word and population consistency tests, with no neural imports."""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from math import comb
import random
import unittest

from jointgnn.core import Pairs
from jointgnn.e1_graphs import bfs_labels, schedule_graph
from jointgnn.graphs import build_structure, permute, population, sample, symbolic_success
from jointgnn.io import config
from jointgnn.metrics import aggregate, decisions, hindsight, reference, score_row
from jointgnn.plans import (FIXED, METHODS, TOPOLOGIES, Panel, Unit, balanced, covers,
                            demands, design_rows, exact_slots, fit_key, fits, fixed_word,
                            legal_words, panels, target, transfer, units)
from jointgnn.report import avg_sd, paired


class Design(unittest.TestCase):
    def test_exact_training_matrix(self):
        cfg = config()[0]["neural"]
        rows = list(design_rows(cfg))
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(r["fits"] for r in rows), 785)
        self.assertEqual(sum(r["refit_candidates"] for r in rows), 500)
        self.assertEqual({(r["train_graphs"], r["val_graphs"], r["test_graphs"]) for r in rows},
                         {(42,10,11), (119,45,55), (56,8,10)})
        for unit in units(cfg):
            jobs = list(fits(unit, cfg))
            self.assertEqual(len(jobs), len({fit_key(*x) for x in jobs}))
            self.assertEqual(jobs[0][1], "oracle")
        self.assertEqual(len(set(p.key for p in panels(cfg))), 10)

    def test_held_out_gaps(self):
        u = Unit("gap", 2, 0)
        self.assertEqual(demands(u, 5, "train"), ((2,5),))
        self.assertEqual({b-a for a, b in demands(u, 11, "val")}, {2})
        self.assertEqual({b-a for a, b in demands(u, 12, "test")}, {1})
        with self.assertRaises(ValueError):
            demands(u, 4, "train")

    def test_transfer_and_tie_rule(self):
        for k in (1, 2):
            for slots in exact_slots(10, k):
                for d in (3, 5, 10, 11, 12, 14, 23):
                    result = transfer(slots, 10, d)
                    self.assertTrue(1 <= result[0] <= result[-1] <= d)
                    self.assertEqual(tuple(sorted(set(result))), result)
                    if d == 10:
                        self.assertEqual(slots, result)
        self.assertEqual(transfer((2, 5), 6, 4), (2,4))
        self.assertEqual(balanced(7, 2), (3,6))

    def test_schedule_matches_brute_force(self):
        for D, A in ((2, ()), (3, (2,)), (4, (2,4))):
            for h in range(6):
                for letters in product("FW", repeat=h):
                    word = "".join(letters)
                    raw = any(all(letters[p[j-1]] == "F" for j in A)
                              for p in combinations(range(h), D))
                    self.assertEqual(covers(D, A, word), raw)
        self.assertFalse(covers(3, (2,), "FWW"))
        self.assertTrue(covers(3, (2,), "FFW"))
        self.assertEqual(target(4, (2,4), 3), "WFWFWWW")

    def test_caps_and_uniform_words(self):
        for p in (Panel(4), Panel(4,3)):
            for method in FIXED:
                w = fixed_word(method, p, 2, A=(2,4), slots=(1,6), d0=10, rng=random.Random(33))
                self.assertEqual(len(w), p.rounds)
                self.assertEqual(w.count("F"), p.rounds if method == "joint" else
                                 0 if method == "weak" else 2)
                if method != "joint":
                    self.assertEqual(w[0], "W")
            self.assertEqual(len(legal_words(p.rounds,2)), sum(comb(p.rounds-1,k) for k in range(3)))

    def test_independent_template_and_query_construction(self):
        for D, A in ((2, ()), (2, (2,)), (3, (3,)), (4, (2,3))):
            item = sample(D, A)
            self.assertEqual(item.g, schedule_graph(D,A))
            self.assertEqual(dict(zip(item.queries, item.labels)), bfs_labels(item.g))
            self.assertEqual(len(item.g), 5*(D+1+len(A)))
            self.assertEqual(len(item.queries), 4)
            self.assertEqual(sum(item.labels), 2)
        mutated = [sample(3, (2,), v) for v in TOPOLOGIES]
        n = len(sample(3,(2,)).g)
        self.assertEqual([len(z.g)-n for z in mutated], [1,11,11,11,11])
        for item in mutated:
            self.assertEqual(dict(zip(item.queries, item.labels)), bfs_labels(item.g))

    def test_histogram_and_support(self):
        item = sample(3, (2,))
        raw, p = build_structure(item.g), Pairs([item.g])
        weak = p.step(p.base, "W")
        self.assertEqual(sorted(Counter(weak).values()), sorted(v for _,v in raw.histogram1))
        self.assertEqual(sum(raw.histogram0), len(p.dim))
        self.assertEqual(sum(v for _,v in raw.histogram1), len(p.dim))
        for slot, first, size in raw.rows:
            j, channel = divmod(slot, 9)
            self.assertEqual(list(zip(raw.left[first:first+size], raw.right[first:first+size])),
                             list(dict(p.groups[j])[channel]))
        other, mapping = permute(item, random.Random(42))
        alt = build_structure(other.g)
        self.assertEqual((raw.histogram0, raw.histogram1), (alt.histogram0, alt.histogram1))
        self.assertEqual(sorted(mapping), list(range(4)))

    def test_small_symbolic_certificates(self):
        item = sample(3, (2,))
        exact = symbolic_success(item, words=("WWW","WWF","WFW","FFFF"))
        self.assertTrue(all(v["separable"] == v["embedding"] for v in exact.values()))
        other = sample(2, (2,), "leaf")
        cert = symbolic_success(other)
        self.assertEqual(set(cert), {"WW","WF"})
        with self.assertRaises(ValueError):
            score_row("WF", "WF", "00", other, 3, 1)
        r = score_row("WF", "WF", "00", other, 3, 1, certificate=cert)
        self.assertEqual(r["covered"], int(cert["WF"]["separable"]))

    def test_reference_matches_tiny_population(self):
        u, panel = Unit("uniform", 1, 0), Panel(3)
        items = population(u, panel, "test")
        ref = reference(items, panel, u, [build_structure(z.g) for z in items])
        self.assertEqual((ref["K"], ref["C"], ref["fixed_optimal"]), (2,1,.75))
        self.assertGreaterEqual(ref["preview_hist_ceiling"], ref["initial_hist_ceiling"])
        with self.assertRaises(ValueError):
            reference(items, panel, Unit("gap",2,0), [])


class ReportDesign(unittest.TestCase):
    def test_count_suppressed_and_over_cap(self):
        ledger = decisions("WFWW", "WFFF", "0011", 1)
        self.assertEqual((ledger["calls"], ledger["rejected"], ledger["cap_violations"]), (1,2,0))
        self.assertEqual(decisions("FFFF","FFFF","0000",1,endpoint=True)["over_reference_cap"], 3)
        with self.assertRaises(ValueError):
            decisions("WFFW", "WFFW", "0000", 1)

    def test_graph_weight_and_conditional(self):
        a = sample(3, (2,))
        b = sample(3, (3,))
        hit = score_row("WFW", "WFW", "000", a, 4, 1)
        miss = score_row("WFW", "WFW", "000", b, 2, 1)
        self.assertIsNone(aggregate([miss])[1]["accuracy_given_coverage"])
        _, m = aggregate([hit, hit, miss])
        self.assertEqual((m["accuracy"], m["coverage"], m["accuracy_given_coverage"]), (.75,.5,1.))

    def test_hindsight_is_not_a_fixed_policy(self):
        data = [dict(sample=g, executed=w, accuracy=float(i == j))
                for i,g in enumerate(("x","y")) for j,w in enumerate(("WF","WW"))]
        res = hindsight(data, ["WF","WW"])
        self.assertEqual((res["best_per_graph"], res["best_common"]), (1.,.5))
        with self.assertRaises(ValueError):
            hindsight(data[:-1], ["WF","WW"])

    def test_seed_differences_and_undefined_values(self):
        raw = [dict(track="uniform", k="1", panel="a", regime="frozen", unit=f"u{s}",
                    seed=s, sample=i, method=m, accuracy=float(m.startswith("online")))
               for m in METHODS for i in ("x","y") for s in (0,1)]
        graphs, seeds = paired(raw)
        self.assertEqual((len(graphs), len(seeds)), (16,8))
        self.assertTrue(all(r["delta"] == 1. for r in seeds))
        means = avg_sd(seeds, ("from_method", "subtract"), ("delta","z"), 2)
        self.assertTrue(all(r["delta_sd"] == 0. and r["z"] is None for r in means))
        with self.assertRaises(ValueError):
            paired(raw[:-1])
