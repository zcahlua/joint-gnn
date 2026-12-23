"""Unlabelled graph census and independent E1 construction. Stdlib only."""
from collections import defaultdict, deque
from itertools import combinations, permutations, product
from math import factorial

from .core import classify, edges, graph, require


def _colour_key(g):
    """Isomorphism invariant used only to prune an exact bijection search."""
    c = tuple(map(len, g))
    while True:
        rows = [(c[x], tuple(sorted(c[y] for y in ns))) for x, ns in enumerate(g)]
        names = {r: i for i, r in enumerate(sorted(set(rows)))}
        new = tuple(names[r] for r in rows)
        if len(names) == len(set(c)):
            return tuple(sorted(rows)), new
        c = new


def _matches(g, c, h, d):
    images = {x: [y for y in range(len(h)) if d[y] == c[x]] for x in range(len(g))}
    order = sorted(images, key=lambda x: (len(images[x]), -len(g[x]), x))
    chosen, used = {}, set()

    def extend(i):
        if i == len(order):
            return True
        x = order[i]
        for y in images[x]:
            if y in used or any((s in g[x]) != (t in h[y]) for s, t in chosen.items()):
                continue
            chosen[x] = y
            used.add(y)
            if extend(i + 1):
                return True
            used.remove(y)
            del chosen[x]
        return False

    return extend(0)


class Census:
    def __init__(self):
        self.reps = []
        self.origins = []
        self.buckets = defaultdict(list)

    def add(self, g, origin):
        key, colour = _colour_key(g)
        for i, old in self.buckets[key]:
            if _matches(g, colour, self.reps[i], old):
                self.origins[i].add(origin)
                return i
        i = len(self.reps)
        self.buckets[key].append((i, colour))
        self.reps.append(g)
        self.origins.append({origin})
        return i


def burnside(n):
    """Number of unlabelled graphs, independently by permutation edge orbits."""
    total = 0
    for p in permutations(range(n)):
        unseen = set(combinations(range(n), 2))
        orbits = 0
        while unseen:
            e = next(iter(unseen))
            orbits += 1
            while e in unseen:
                unseen.remove(e)
                x, y = e
                e = tuple(sorted((p[x], p[y])))
        total += 1 << orbits
    q, r = divmod(total, factorial(n))
    require(not r, "Burnside integrality", n)
    return q


def _ring(xs):
    return list(zip(xs, xs[1:] + xs[:1]))


def joined(a, b, bridge, tail=0):
    """bridge = -1 shares an edge, 0 a vertex, >0 a path of that many edges."""
    left = list(range(a))
    if bridge == -1:
        right = [0, 1] + list(range(a, a + b - 2))
        path = []
    else:
        path = [0] + list(range(a, a + bridge))
        right = [path[-1]] + list(range(a + bridge, a + bridge + b - 1))
    n = max(right) + 1
    pendant = [0] + list(range(n, n + tail))
    return graph(n + tail, _ring(left) + _ring(right) + list(zip(path, path[1:]))
                 + list(zip(pendant, pendant[1:])))


def delay_graph():
    return graph(12, _ring(list(range(6))) +
                 [(0, 6), (6, 7), (3, 8), (8, 9), (8, 10), (5, 11)])


def boundary_graph():
    """The E5-only m=5 example from Appendix 'Why the six-cycle hypothesis matters'."""
    es = [(i, 10) for i in range(5)]
    n = 11
    for i, j in product(range(5), repeat=2):
        es.extend([(i, n), (5 + j, n)])
        if (i < 2 and j < 2) or (i >= 2 and j >= 2 and (j - i) % 3 in (0, 1)):
            es.append((n, n + 1))
            n += 1
        n += 1
    return graph(n, es)


def corpus(max_n, smoke, progress):
    bag = Census()
    basis = [()]
    counts = {}
    for n in range(1, max_n + 1):
        start = len(bag.reps)
        for g in basis:
            base = edges(g)
            for mask in range(1 << (n - 1)):
                extra = [(x, n - 1) for x in range(n - 1) if (mask >> x) & 1]
                bag.add(graph(n, base + extra), "atlas")
        basis = bag.reps[start:]
        counts[str(n)] = len(basis)
        require(len(basis) == burnside(n), "incomplete atlas", n)
        progress("census", n=n, graphs=len(basis))
    lengths = (3, 4) if smoke else range(3, 9)
    for a in lengths:
        bag.add(graph(a + 1, [(0, x) for x in range(1, a + 1)]), f"star:{a}")
        bag.add(graph(a, _ring(list(range(a)))), f"cycle:{a}")
        for b in lengths:
            if a <= b:
                bag.add(joined(a, b, 0), f"shared_vertex:{a},{b}")
                bag.add(joined(a, b, -1), f"shared_edge:{a},{b}")
            for k, t in product((1,) if smoke else range(1, 5), range(2 if smoke else 4)):
                bag.add(joined(a, b, k, t), f"bridge_tail:{a},{b},{k},{t}")
    bag.add(delay_graph(), "delay12")
    if not smoke:
        bag.add(boundary_graph(), "boundary46")
    # The first conflicting representative is chosen in this reproducible order.
    ids = sorted(range(len(bag.reps)), key=lambda i: (len(bag.reps[i]), len(edges(bag.reps[i])), i))
    gs = [bag.reps[i] for i in ids]
    sources = [sorted(bag.origins[i]) for i in ids]
    promises = [classify(g) for g in gs]  # Explicit simple cycles, lengths 3 through 6.
    return gs, sources, promises, counts


def schedule_graph(D: int, A: tuple[int, ...]) -> tuple[frozenset[int], ...]:
    """Physical, one-based positions. No query metadata or attributes are returned."""
    if D < 2 or len(set(A)) != len(A) or any(not 2 <= j <= D for j in A):
        raise ValueError("Expected D >= 2 and distinct physical positions in 2..D")
    pos = [0, -2, 2]
    for j in range(2, D + 1):
        x = pos[j - 1]
        pos.append(x + (1 if x > 0 else -1) * (4 if j in A else 2))
    lo, hi = min(pos), max(pos)
    n = 2 * (hi - lo + 1)
    ends = [(x, x + 2) for x in range(n - 2)]

    def main(i, bit):
        return 2 * (pos[i] - lo) + bit

    ends.extend((main(D, b), main(D + 1, c)) for b, c in product((0, 1), repeat=2))
    for roles in [(i, i + 1) for i in range(1, D)] + [(i - 1, i + 1) for i in sorted(A)]:
        ends.extend((n, main(j, b)) for j in roles for b in (0, 1))
        n += 1
    return graph(n, ends)


def bfs_labels(g):
    """No construction labels. Select E[B], then search E_* in the original graph."""
    v2 = {x for x, adj in enumerate(g) if len(adj) == 2}
    B = {x for x, adj in enumerate(g) if len(adj) >= 3 and adj & v2}
    answers = {}
    for x, y in edges(g):
        if x not in B or y not in B:
            continue
        seen, todo = {x}, deque([x])
        while todo:
            v = todo.popleft()
            for w in g[v] - seen:
                if v in v2 or w in v2:
                    seen.add(w)
                    todo.append(w)
        answers[x, y] = int(y in seen)
    return answers
