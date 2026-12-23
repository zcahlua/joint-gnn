"""Small standard-library E4 checks. No dataset, network, GPU or model training."""
import csv
import io
import json
import tempfile
import unittest
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from jointgnn import e4, e4_reports, e4_score
from jointgnn.core import Pairs, graph


def make(uid, n, bonds):
    return dict(id=str(uid), n=n, split='val',
                edges=[[x, y, t] for a, b, t in bonds for x, y in ((a, b), (b, a))])


def parse(*records):
    return e4_score.parse(b'\n'.join(json.dumps(r).encode() for r in records))


class E4Tests(unittest.TestCase):
    def test_inputs(self):
        valid = make('x', 4, [(2, 0, 1), (0, 1, 2), (1, 3, 1)])
        row, empty, no_edges = parse(valid, make('y', 3, [(0, 1, 1)]), make('z', 0, []))
        self.assertEqual(row.bonds, ((0, 1, 2), (0, 2, 1), (1, 3, 1)))
        self.assertEqual(row.q, 2)
        self.assertEqual([empty.status, no_edges.status], ['empty', 'empty'])
        self.assertEqual([r.issue for r in parse(valid, valid)], ['duplicate_id'] * 2)
        for issue, fields in [
            ('self_loop', dict(edges=[[0, 0, 1]])),
            ('missing_reverse', dict(edges=[[1, 0, 0]])),
            ('inconsistent_reverse', dict(edges=[[1, 0, 0], [0, 1, 3]])),
            ('duplicate_arc', dict(edges=valid['edges'] * 2)),
            ('bad_triple', dict(edges=[[1, 0, True]])),
            ('bad_vertex', dict(n=3)),
            ('bad_n', dict(n=True)),
            ('bad_id', dict(id=3)),
            ('bad_split', dict(split='valid')),
        ]:
            self.assertEqual(parse(dict(valid, **fields))[0].issue, issue)
        self.assertEqual(e4_score.parse(b'{bad')[0].issue, 'bad_json')

    def test_grouping_requires_exact_isomorphism(self):
        # Same degrees and neighbour degrees, distinct topology.
        cycle = [(i, (i + 1) % 6, 0) for i in range(6)]
        triangles = [(a, b, 0) for i in (0, 3) for a, b in combinations(range(i, i+3), 2)]
        renamed = [((5*u+1) % 6, (5*v+1) % 6, u) for u, v, _ in triangles]
        rows = parse(make(1, 6, cycle), make(2, 6, triangles), make(3, 6, renamed))
        self.assertEqual(e4_score.topologies(rows, smoke=True), {1: 1, 2: 2, 3: 2})

    def test_words_and_explicit_pair_enumeration(self):
        self.assertEqual([len(ws) for ws in e4_score.WORDS.values()], [6, 4, 7, 8, 29])
        self.assertEqual(len(e4_score.ALL_WORDS), 42)
        bonds = [(0, 2, 0), (2, 3, 1), (3, 1, 2), (1, 4, 0)]
        renamed = [(4-v, 4-u, t+2) for u, v, t in reversed(bonds)]
        row, other = parse(make(1, 5, bonds), make(2, 5, renamed))
        result = e4_score.score(row)
        second = e4_score.score(other)
        self.assertEqual(result['separated'], second['separated'])
        # Do not reuse the optimized tied-pair counting rule.
        pairs = Pairs([graph(5, [(u, v) for u, v, _ in bonds])])
        for word, n in result['separated'].items():
            c = pairs.execute(word)
            keys = [sorted([c[pairs.index[0][u, v]], c[pairs.index[0][v, u]]]) for u, v, _ in bonds]
            direct = sum(keys[i] != keys[j] and bonds[i][2] != bonds[j][2]
                         for i, j in combinations(range(len(bonds)), 2))
            self.assertEqual(n, direct)
        self.assertEqual(result['beta_levels'][0]['newly_separated'], 4)
        self.assertEqual(result['beta_inf'], 1)

    def test_closure_never_stops_on_edge_plateau(self):
        # Abstract partitions on six rows. F splits auxiliary rows twice before
        # the edge classes change. The legal grid cannot see the last split.
        class MockPairs:
            states = [(0, 0, 0, 0, 1, 1), (0, 0, 0, 1, 2, 2),
                      (0, 0, 1, 2, 3, 3), (0, 1, 2, 3, 4, 4)]
            base = states[0]
            index = [{(0, 1): 0, (1, 2): 1}]

            def __init__(self, _):
                pass

            def step(self, c, a):
                return c if a == 'W' else self.states[min(self.states.index(c) + 1, 3)]

            def key(self, c, j):
                return c[j], c[j]

        row = parse(make('z', 3, [(0, 1, 1), (1, 2, 2)]))[0]
        with patch.object(e4_score, 'Pairs', MockPairs):
            res = e4_score.score(row)
        self.assertEqual(set(res['separated'].values()), {0})
        self.assertEqual([v['newly_separated'] for v in res['beta_levels']], [0, 0, 0, 1])
        self.assertEqual(res['beta_inf'], 0)

    def test_exact_ties_and_group_resampling(self):
        setting = (4, 1)
        a, b = e4_score.WORDS[setting][:2]
        rows = [e4_score.Record(i, q=10) for i in (1, 2, 3)]
        scores = {i: dict(separated=dict.fromkeys(e4_score.ALL_WORDS, 0)) for i in (1, 2, 3)}
        for i, hit in enumerate((1, 2, 0), 1):
            scores[i]['separated'][a] = hit
        scores[3]['separated'][b] = 3
        result, _ = e4_reports.panel(rows, scores, setting)
        self.assertEqual(result['hindsight_word'], a)
        self.assertEqual(result['n_optimal_words'], 2)
        self.assertEqual(result['delta_exact'], '1/10')
        for i in (1, 2, 3):
            scores[i]['separated'][a if i != 3 else b] = 10
        stream = io.StringIO()
        fields = ['D', 'b', 'draw', 'graphs', 'mean_graph_optimum', 'shared_optimum', 'delta']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        list(e4_reports.bootstrap(rows, {1: 1, 2: 1, 3: 3}, scores, 30, 7, True, {}, writer))
        draws = [r for r in csv.DictReader(io.StringIO(stream.getvalue())) if r['D']+r['b'] == '41']
        self.assertEqual({int(r['graphs']) for r in draws}, {2, 3, 4})
        for r in draws:
            gap = 1/3 if r['graphs'] == '3' else 0
            self.assertAlmostEqual(float(r['delta']), gap)
            self.assertAlmostEqual(float(r['shared_optimum']), 1-gap)
        self.assertIsNone(e4_reports.panel([], {}, setting)[0]['delta'])

    def test_hindsight_is_not_validation_selection(self):
        setting = (6, 1)
        a, b = e4_score.WORDS[setting][:2]
        val = e4_score.Record(1, q=1)
        test = e4_score.Record(2, q=4)
        scores = {i: dict(separated=dict.fromkeys(e4_score.ALL_WORDS, 0)) for i in (1, 2)}
        scores[1]['separated'][a] = 1
        scores[2]['separated'][b] = 4
        scores[2]['separated'][a] = 1
        chosen = e4_reports.panel([val], scores, setting)[0]['hindsight_word']
        heldout, _ = e4_reports.panel([test], scores, setting, chosen)
        self.assertEqual(heldout['hindsight_word'], b)
        self.assertEqual(heldout['validation_word'], a)
        self.assertEqual(heldout['validation_word_test_exact'], '1/4')

    def test_smoke_resume_and_heldout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = e4.run({}, out, smoke=True)
            self.assertEqual(first['counts'], dict(invalid=1, empty=1, eligible=6))
            self.assertEqual(first['topologies']['train_overlap'], {'val': 1, 'test': 1})
            val, test = first['table3']
            self.assertEqual(test['validation_word'], val['hindsight_word'])
            self.assertEqual(test['validation_word_test_exact'], '1/2')
            with (out / 'E4_panels.csv').open() as f:
                panels = list(csv.DictReader(f))
            self.assertEqual(len(panels), 25)
            filtered = [p for p in panels if p['variant'] != 'all' and p['split'] == 'test']
            self.assertEqual(Fraction(filtered[0]['validation_word_test_exact']), Fraction(3, 4))
            second = e4.run({}, out, smoke=True)
            self.assertEqual(second['cached_graphs'], 6)
            self.assertEqual(second['calls_now'], {'W': 0, 'F': 0})
            self.assertEqual(first['calls_now'], second['calls_including_cached'])
            self.assertEqual(first['artifacts_sha256'], second['artifacts_sha256'])
            self.assertEqual(e4.run({'bootstrap': 0}, out, smoke=True)['bootstrap_status'],
                             'skipped_nonpaper')
            cache = next((out / 'E4_cache').glob('*/*.json'))
            data = json.loads(cache.read_bytes())
            data['payload']['rows'][0]['beta_inf'] = -1
            cache.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'checkpoint verification'):
                e4.run({}, out, smoke=True)


if __name__ == '__main__':
    unittest.main()
