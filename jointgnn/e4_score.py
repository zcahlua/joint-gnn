"""E4. Input checks, unlabelled topology groups and exact within-graph refinements."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import permutations, product

from .core import Pairs, graph, intern, require

SPLITS = ('train', 'val', 'test')
SETTINGS = ((6, 1), (4, 1), (4, 2), (8, 1), (8, 2))
WORDS = {(d, b): tuple('W' + ''.join(t) for t in product('FW', repeat=d - 1)
                     if t.count('F') <= b) for d, b in SETTINGS}
ALL_WORDS = sorted({w for words in WORDS.values() for w in words}, key=lambda w: (len(w), w))


@dataclass(frozen=True)
class Record:
    line: int
    uid: str | None = None
    split: str = 'unknown'
    n: int = 0
    bonds: tuple = ()  # (u,v,type_id), ordered by (u,v), u < v
    q: int = 0
    issue: str = ''

    @property
    def status(self):
        return 'invalid' if self.issue else 'eligible' if self.q else 'empty'


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON keys')
    return obj


def parse_row(line, raw):
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError):
        return Record(line, issue='bad_json')
    if not isinstance(obj, dict):
        return Record(line, issue='non_object')
    uid, split, n, edges = (obj.get(k) for k in ('id', 'split', 'n', 'edges'))
    row = Record(line, uid if isinstance(uid, str) and uid.strip() else None,
                 split if split in SPLITS else 'unknown')
    if not row.uid:
        return replace(row, issue='bad_id')
    if row.split == 'unknown':
        return replace(row, issue='bad_split')
    if type(n) is not int or n < 0:
        return replace(row, issue='bad_n')
    if not isinstance(edges, list):
        return replace(row, issue='bad_edges')
    arcs = {}
    for e in edges:
        if not isinstance(e, list) or len(e) != 3 or any(type(a) is not int for a in e):
            return replace(row, issue='bad_triple')
        x, y, label = e
        if not (0 <= x < n and 0 <= y < n):
            return replace(row, issue='bad_vertex')
        if x == y:
            return replace(row, issue='self_loop')
        if (x, y) in arcs:
            return replace(row, issue='duplicate_arc')
        arcs[x, y] = label
    for (x, y), label in arcs.items():
        if (y, x) not in arcs:
            return replace(row, issue='missing_reverse')
        if arcs[y, x] != label:
            return replace(row, issue='inconsistent_reverse')
    bonds = tuple(sorted((x, y, t) for (x, y), t in arcs.items() if x < y))
    m = len(bonds)
    q = (m * m - sum(k * k for k in Counter(t for _, _, t in bonds).values())) // 2
    return replace(row, n=n, bonds=bonds, q=q)


def parse(data: bytes):
    rows = [parse_row(i, raw) for i, raw in enumerate(data.splitlines(), 1)]
    if not rows:
        raise ValueError('Empty E4 input file')
    ids = Counter(r.uid for r in rows if r.uid)
    return [replace(r, bonds=(), q=0, issue='duplicate_id') if ids[r.uid] > 1 else r
            for r in rows]


def _isomorphic(a, b, smoke):
    if smoke:  # deliberately limited to tiny test fixtures
        require(len(a) == len(b) <= 7, 'smoke fixture size')
        return any(all({p[v] for v in ns} == b[p[u]] for u, ns in enumerate(a))
                   for p in permutations(range(len(a))))
    import networkx as nx

    def nx_graph(g):
        result = nx.Graph()
        result.add_nodes_from(range(len(g)))
        result.add_edges_from((u, v) for u, ns in enumerate(g) for v in ns if u < v)
        return result
    return nx.is_isomorphic(nx_graph(a), nx_graph(b))


def topologies(records, smoke=False):
    """Return line -> first line in the isomorphism class, including valid Q=empty graphs."""
    buckets = defaultdict(list)
    groups = {}
    for row in records:
        if row.issue:
            continue
        g = graph(row.n, ((u, v) for u, v, _ in row.bonds))
        # An invariant only prunes candidates. Require a real bijection for every merge.
        key = tuple(sorted(tuple(sorted(len(g[v]) for v in ns)) for ns in g))
        for group, rep in buckets[key]:
            if _isomorphic(g, rep, smoke):
                groups[row.line] = group
                break
        else:
            buckets[key].append((row.line, g))
            groups[row.line] = row.line
    return groups


def score(row):
    """No label is used in a state, transition, word set or stopping rule."""
    require(row.status == 'eligible')
    pairs = Pairs([graph(row.n, ((u, v) for u, v, _ in row.bonds))])
    edges = [pairs.index[0][u, v] for u, v, _ in row.bonds]
    labels = [t for _, _, t in row.bonds]
    transitions, counts = {}, {}

    def step(c, action):
        if (c, action) not in transitions:
            transitions[c, action] = pairs.step(c, action)
        return transitions[c, action]

    def keys(c):
        return intern(pairs.key(c, j) for j in edges)

    def count(c):
        # Subtract each tied pair of unlike labels once, at its later edge.
        if c not in counts:
            total, same = Counter(), Counter()
            separated = row.q
            for key, label in zip(keys(c), labels):
                separated -= total[key] - same[key, label]
                total[key] += 1
                same[key, label] += 1
            require(0 <= separated <= row.q)
            counts[c] = separated
        return counts[c]

    # Joint-budget closure on the full ordered support, independent of the D,b grid.
    def close(c):
        while True:
            nxt = step(c, 'W')
            if nxt == c:
                return c
            require(len(set(nxt)) > len(set(c)), 'non-refining W')
            c = nxt

    current, prev = close(pairs.base), 0
    levels = []
    while True:
        k = count(current)
        require(k >= prev)
        levels.append(dict(beta=len(levels), newly_separated=k - prev, separated=k,
                           support_classes=len(set(current)), edge_classes=keys(current)))
        nxt = close(step(current, 'F'))
        if nxt == current:
            break
        require(len(set(nxt)) > len(set(current)), 'non-refining closure')
        current, prev = nxt, k

    separated = {}
    for word in ALL_WORDS:
        c = pairs.base
        for action in word:
            c = step(c, action)
        separated[word] = count(c)
        limit = levels[min(word.count('F'), len(levels) - 1)]['separated']
        require(separated[word] <= limit, 'closure inconsistency', row.line, word)
    calls = Counter(a for _, a in transitions)
    return dict(line=row.line, support=len(pairs.base), separated=separated,
                beta_levels=levels, beta_inf=row.q - k,
                computed_W=calls['W'], computed_F=calls['F'])
