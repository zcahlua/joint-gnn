"""Tiny deterministic unit fixtures. No census, study, training, or data access."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from jointgnn import e1_decoder as dec
from jointgnn.core import Pairs, classify, graph, intern
from jointgnn.e1 import configuration, run
from jointgnn.e1_graphs import Census, bfs_labels, joined
from jointgnn.e1_recovery import Audit, collisions
from jointgnn.e1_replay import Evidence, Replay
from jointgnn.e1_schedule import bfs, embeddings, rank


class TestE1(unittest.TestCase):
    def test_exact_isomorphism_is_stronger_than_degree_signatures(self):
        cycle = graph(6, [(x, (x + 1) % 6) for x in range(6)])
        triangles = graph(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
        permuted = graph(6, [(0, 2), (2, 4), (4, 3), (3, 1), (1, 5), (5, 0)])
        bag = Census()
        self.assertEqual(bag.add(cycle, "base"), bag.add(permuted, "permutation"))
        self.assertNotEqual(bag.add(cycle, "again"), bag.add(triangles, "regular"))
        self.assertEqual(len(bag.reps), 2)

    def test_cycles_and_path_lengths(self):
        self.assertEqual(classify(joined(3, 3, 0)), (True, True, False))
        self.assertEqual(classify(joined(3, 3, -1)), (False, False, False))
        self.assertEqual(len(joined(3, 4, 2, 1)), 9)

    def test_cross_graph_expansion_and_orientations(self):
        g = graph(3, [(0, 1), (1, 2)])
        h = graph(4, [(0, 2), (2, 1)])
        p = Pairs([g, h])
        raw = Replay([g, h])
        self.assertEqual(raw.pairs, p.pairs)
        self.assertEqual(raw.rev, p.rev)
        for word in ("", "W", "F", "WF", "FW"):
            actual = p.execute(word)
            self.assertEqual(intern(raw.expand(word)), actual)
            self.assertEqual(actual[p.index[0][0, 2]], actual[p.index[1][0, 1]])
        self.assertNotEqual(p.execute("W")[p.index[0][0, 1]], p.execute("W")[p.index[0][1, 0]])
        self.assertEqual(len(raw.groups[0]), 9)

    def test_distinct_images_and_mixed_collisions(self):
        found = list(collisions([0] * 5, [1, 2, 1, 2, 3], [0, 1, 2], [3, 4]))
        self.assertCountEqual(found, [("in", 0, 1), ("out", 3, 4), ("mixed", 0, 3),
                                     ("mixed", 0, 4), ("mixed", 1, 4)])

    def test_independent_label_search(self):
        # The two high-degree vertices have degree-two neighbours.
        # The direct edge disappears from E_*, while a two-edge route may survive.
        pos = graph(5, [(0, 1), (0, 2), (2, 1), (0, 3), (1, 4)])
        neg = graph(8, [(0, 1), (0, 2), (2, 3), (1, 4), (4, 5), (0, 6), (1, 7)])
        self.assertEqual(bfs_labels(pos), {(0, 1): 1})
        self.assertEqual(bfs_labels(neg), {(0, 1): 0})

    def test_embeddings_include_skips_and_leading_normalization(self):
        self.assertEqual(list(embeddings("WF", "FFF")), [(1, 2), (1, 3), (2, 3)])
        self.assertEqual(list(embeddings("FF", "FW")), [])
        self.assertEqual(rank("FF", "FW"), 1)
        self.assertEqual(rank("WFW", "WWFF"), 3)

    def test_bfs_exhaustion_vs_cutoff(self):
        def constant(s, a):
            return s
        tree = bfs(0, constant, "WFW", 4)
        self.assertEqual(tree.shortest, ["", "W", "WF", "WFW"])
        self.assertEqual(tree.follow("WWWFFW"), tree.follow("WFW"))
        self.assertEqual(tree.missing, 0)
        small = bfs(0, constant, "WFW", 1)
        self.assertEqual(small.missing, 2)
        self.assertIsNone(small.follow("WF"))

    def test_decisions_from_prior_state(self):
        self.assertEqual(dec.choose(dec.initial(1)), ("W", None))
        diag = dec.State(1, ((0, 2, 3, 0),), bytes([0]), bytes([0]))
        self.assertEqual(dec.choose(diag), ("W", True))
        self.assertEqual(dec.choose(diag._replace(signatures=((0, 2, 4, 0),))), ("F", False))
        pulse = dec.State(2, ((2, 1, 5, 0),), bytes([2]), bytes([1]))
        self.assertEqual(dec.choose(pulse), ("F", True))
        self.assertEqual(dec.choose(pulse._replace(fresh=bytes([0]))), ("W", False))

    def test_second_step_uses_actual_joint_rows(self):
        x, y = (2, 1, 2, 3), (2, 1, 3, 3)
        b22 = [x, x, y, y]
        edge = (1, 0, 2, 3)
        pool = [(s, 0) for s in b22]
        self.assertEqual(dec._decide(edge, pool, b22, None, None), 0)
        self.assertEqual(dec._decide(edge, pool, b22, [], [(x, x), (y, y)]), 0)
        self.assertEqual(dec._decide(edge, pool, b22, [], [(x, y), (y, x)]), 1)

    def test_tiny_path_full_support_stability_and_replay(self):
        g = graph(4, [(0, 1), (1, 2), (2, 3)])
        rows = []
        with TemporaryDirectory() as td, ExitStack() as stack:
            ev = Evidence(stack, Path(td))
            audit = Audit([g], [["fixture"]], [(True, True, True)], ev, rows.append)
            audit.prefix(0)
            self.assertTrue(audit.pure(3, 12)["stable_comparison_completed"])
            legacy = [r for r in rows if r["relation"] == "legacy10_depth_3t_minus_2"]
            current = [r for r in rows if r["relation"] == "depth_2t_minus_1"]
            self.assertEqual([(r["source"], r["target"]) for r in legacy],
                             [("W", "F"), ("WWWW", "FF"), ("WWWWWWW", "FFF")])
            self.assertEqual([len(r["source"]) for r in current], [1, 3, 5])
            self.assertEqual(audit.legacy10["comparisons"], 3 * 14)
            self.assertEqual(audit.counts["comparisons"] + audit.legacy10["comparisons"],
                             sum(r["comparisons"] for r in rows))
            self.assertEqual(audit.counts["violations"], 0)
            self.assertEqual(rows[0]["comparisons"], 6)
            self.assertEqual(rows[1]["comparisons"], 14)
            raw, rel = ev.get("fixture", [g], ("W", "FF"))
            with gzip.open(Path(td) / rel, "rt") as fp:
                data = json.load(fp)
            self.assertEqual(data["levels"]["FF"]["ids"], list(raw.expand("FF")))
            cut = Audit([g], [["fixture"]], [(True, True, True)], ev, rows.append)
            self.assertFalse(cut.pure(1, 1)["stable_comparison_completed"])
            self.assertEqual(cut.counts["unresolved"], 1)

    def test_writer_keeps_unresolved_evidence(self):
        def item(key, unresolved=0):
            return dict(check=key, graphs=1, comparisons=1, violations=0, unresolved=unresolved)

        with TemporaryDirectory() as td, patch("jointgnn.e1.recovery") as recovery, \
                patch("jointgnn.e1.schedule") as schedule:
            recovery.return_value = (item("recovery"), {})
            schedule.return_value = ([item("schedule", 1), item("decoder")], {})
            with self.assertRaises(RuntimeError):
                run({}, Path(td))
            summary = json.loads((Path(td) / "summary.json").read_text())
            self.assertEqual(summary["status"], "unresolved")
            self.assertEqual(len((Path(td) / "table1.csv").read_text().splitlines()), 4)
            with self.assertRaises(FileExistsError):
                run({}, Path(td))

    def test_config_rejects_invalid_cutoffs(self):
        with self.assertRaises(ValueError):
            configuration({"state_limit": 0}, False)
        with self.assertRaises(ValueError):
            configuration({"host_max_len": True}, False)
        self.assertEqual(configuration({}, True)[1], "smoke")
        self.assertEqual(configuration({}, False)[1], "protocol")


if __name__ == "__main__":
    unittest.main()
