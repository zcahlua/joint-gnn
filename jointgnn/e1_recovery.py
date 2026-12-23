"""Test exact cross-graph determination on the finite recovery corpus."""
from itertools import combinations, product

from .core import Pairs, edges, require
from .e1_graphs import corpus
from .e1_replay import csv_writer, write_line


def images(source, target, indices):
    """One witness per distinct target image of a source, with singleton fast path."""
    first, multiple = {}, {}
    for j in indices:
        i = first.setdefault(source[j], j)
        if target[i] != target[j]:
            group = multiple.setdefault(source[j], {target[i]: i})
            group.setdefault(target[j], j)
    return first, multiple


def collisions(source, target, inside, outside):
    """One representative per unordered pair of distinct images within a domain.
    For mixed comparisons the in-class image conventionally comes first.
    """
    a, many_a = images(source, target, inside)
    b, many_b = images(source, target, outside)
    for name, groups in (("in", many_a), ("out", many_b)):
        for group in groups.values():
            for i, j in combinations(group.values(), 2):
                yield name, i, j
    for key in b:
        if key not in a:
            continue
        x = many_a[key].values() if key in many_a else (a[key],)
        y = many_b[key].values() if key in many_b else (b[key],)
        for i, j in product(x, y):
            if target[i] != target[j]:
                yield "mixed", i, j


class Audit:
    def __init__(self, gs, origins, promises, evidence, csv):
        self.gs, self.promises, self.evidence, self.csv = gs, promises, evidence, csv
        self.special = {name: i for i, names in enumerate(origins) for name in names
                        if name in ("delay12", "boundary46")}
        self.p = Pairs(gs)
        indices = self.p.edge, range(len(self.p.dim)), range(len(self.p.dim))
        self.masks = {}
        self.sizes = {}
        for k, name in enumerate(("E5_edges", "E6", "girth7")):
            inside, outside = [], []
            for j in indices[k]:
                (inside if promises[self.p.pairs[j][0]][k] else outside).append(j)
            self.masks[name] = inside, outside
            self.sizes[name] = sum(flags[k] for flags in promises)
        self.counts = dict(check="recovery", graphs=self.sizes["E5_edges"],
                           comparisons=0, violations=0, unresolved=0)
        self.extra = dict(out=0, mixed=0, replay_disagreements=0)
        self.legacy10 = dict(comparisons=0, violations=0, out=0, mixed=0)
        self.control_checks = {}

    def implication(self, relation, domain, src, dst, word1, word2):
        inside, outside = self.masks[domain]
        n = dict(in_class=0, out=0, mixed=0)
        for where, i, j in collisions(src, dst, inside, outside):
            n["in_class" if where == "in" else where] += 1
            pairs = [self.p.pairs[t] for t in (i, j)]
            ids = tuple(sorted({g for g, _, _ in pairs}))
            replay, path = self.evidence.get(("recovery", ids), [self.gs[k] for k in ids],
                                             (word1, word2))
            roots = [replay.index[ids.index(g)][x, y] for g, x, y in pairs]
            a, b = replay.oriented(word1, roots), replay.oriented(word2, roots)
            confirmed = a[0] == a[1] and all(l != r for l, r in zip(*b))
            if not confirmed:
                self.extra["replay_disagreements"] += 1
            self.evidence.log(dict(check=domain + "." + relation, domain=where, word=word1,
                                   target_word=word2, pairs=pairs, graph_ids=ids, replay=path,
                                   roots=roots, source_orientations=a, target_orientations=b,
                                   confirmed_both_orientations=confirmed),
                              failure=(where == "in" or not confirmed))
        legacy = relation == "legacy10_depth_3t_minus_2"
        counts = self.legacy10 if legacy else self.counts
        counts["comparisons"] += len(inside)
        counts["violations"] += n["in_class"]
        for k in ("out", "mixed"):
            (self.legacy10 if legacy else self.extra)[k] += n[k]
        self.csv(dict(relation=relation, domain=domain, source=word1, target=word2,
                      graphs=self.sizes[domain], comparisons=len(inside), outside_rows=len(outside),
                      violations=n["in_class"], out_collisions=n["out"], mixed_collisions=n["mixed"],
                      unresolved=0))

    def prefix(self, maximum):
        # Reuse the parent WW calculation as the next W child down that branch.
        def visit(v, old, w=None):
            if w is None:
                w = self.p.step(old, "W")
            f = self.p.step(old, "F")
            ww = self.p.step(w, "W")
            for domain in ("E5_edges", "E6"):
                self.implication("prefix", domain, ww, f, v + "WW", v + "F")
            self.evidence.progress("prefix", word=v, comparisons=self.counts["comparisons"])
            if len(v) < maximum:
                visit(v + "W", w, ww)
                visit(v + "F", f)
        visit("", self.p.base)

    def pure(self, t_max, limit):
        p = self.p
        state = {a: p.base for a in "WF"}
        history = {a: [len(set(p.base))] for a in "WF"}
        stable = {}
        pending, old_bounds = {}, {}
        t = 0

        def legacy(depth, colours):
            if depth in old_bounds:
                self.implication("legacy10_depth_3t_minus_2", "E6", colours, old_bounds.pop(depth),
                                 "W" * depth, "F" * ((depth + 2) // 3))


        # Check girth7 at every depth through the common fixed point, and at
        # least through t_max. Keep J_t only while one of its source depths is pending.
        while t < 2 * t_max - 1 or (len(stable) < 2 and t < limit):
            t += 1
            for a in "WF":
                if a not in stable:
                    h = p.step(state[a], a)
                    history[a].append(len(set(h)))
                    if state[a] == h:
                        stable[a] = t
                    else:
                        require(history[a][-1] > history[a][-2], "lost retained colour", a, t)
                    state[a] = h
            c, j = state["W"], state["F"]
            if t <= t_max or t <= limit:
                self.implication("equal_depth", "girth7", c, j, "W" * t, "F" * t)
                self.implication("equal_depth", "girth7", j, c, "F" * t, "W" * t)
            if t <= t_max:
                self.implication("projection", "E6", j, c, "F" * t, "W" * t)
                pending[2 * t - 1] = j
                old_bounds[3 * t - 2] = j
            if t in pending:
                self.implication("depth_2t_minus_1", "E6", c, pending.pop(t), "W" * t,
                                 "F" * ((t + 1) // 2))
            legacy(t, c)
            self.evidence.progress("pure", depth=t, repeated_at=stable,
                                   classes={a: history[a][-1] for a in "WF"})
        # Legacy checks must not change the main stopping rule or class histories.
        while old_bounds:
            t += 1
            if "W" not in stable:
                c = p.step(c, "W")
            legacy(t, c)
        closed = len(stable) == 2 and max(stable.values()) <= limit
        if closed:
            for a, b in (("W", "F"), ("F", "W")):
                self.implication("stable", "E6", state[a], state[b], a * stable[a], b * stable[b])
        else:
            self.counts["unresolved"] = self.sizes["E6"]
            self.csv(dict(relation="stable", domain="E6", graphs=self.sizes["E6"], comparisons=0,
                          unresolved=self.sizes["E6"]))
            self.evidence.log(dict(check="stability_limit", limit=limit, repeated_at=stable,
                                   unresolved_graphs=self.sizes["E6"]), failure=False)
        return dict(full_support_size=len(p.dim), classes_by_round=history,
                    first_repeated_round=stable, stable_comparison_completed=closed)

    def controls(self, closure):
        # Dedicated replays preserve the channel tables of the analytic examples.
        for name, i in self.special.items():
            delay = name == "delay12"
            expected = {"WW": False, "FF": True, "WWW": True} if delay else {
                "WFW": True, "WWF": False}
            if not delay and closure["stable_comparison_completed"]:
                expected["W" * closure["first_repeated_round"]["W"]] = False
            pairs = [(0, 1), (3, 2)] if delay else [(0, 10), (2, 10)]
            replay, path = self.evidence.get(("control", i), [self.gs[i]], tuple(expected))
            roots = [replay.index[0][e] for e in pairs]
            details = {}
            local = Pairs([self.gs[i]])
            local_roots = [local.index[0][e] for e in pairs]
            for word, split in expected.items():
                colours = replay.oriented(word, roots)
                actual = [l != r for l, r in zip(*colours)]
                symmetric = sorted(colours[0]) != sorted(colours[1])
                c = local.execute(word)
                a, b = local_roots
                checks = actual + [symmetric, c[a] != c[b], c[local.rev[a]] != c[local.rev[b]],
                                   local.key(c, a) != local.key(c, b)]
                details[word] = dict(orientations=colours, splits=checks, expected_split=split)
                self.counts["comparisons"] += 1
                bad = not all(z == split for z in checks)
                self.csv(dict(relation=name, domain="control", source=word, target="split" if split
                              else "tie", graphs=1, comparisons=1, outside_rows=0, violations=int(bad),
                              out_collisions=0, mixed_collisions=0, unresolved=0))
                if bad:
                    self.counts["violations"] += 1
                    self.evidence.log(dict(check=name, word=word, graph_id=i, roots=roots,
                                           replay=path, result=details[word]), failure=True)
            flags = (True, True, False) if delay else (True, False, False)
            require(self.promises[i] == flags, "analytic control outside expected class", name)
            self.control_checks[name] = dict(graph_id=i, roots=roots, details=details, replay=path)
            self.evidence.log(dict(check=name, **self.control_checks[name]), failure=False)


def recovery(cfg, smoke, out, stack, evidence):
    gs, origins, promises, census = corpus(cfg["atlas_max_n"], smoke, evidence.progress)
    with (out / "graphs.jsonl").open("x", encoding="utf-8") as fp:
        for i, (g, tags, (e5, e6, g7)) in enumerate(zip(gs, origins, promises)):
            write_line(fp, dict(id=i, n=len(g), edges=edges(g), origins=tags, E5=e5, E6=e6, girth7=g7))
    csv = csv_writer(stack, out, "recovery.csv",
                     "relation domain source target graphs comparisons outside_rows violations "
                     "out_collisions mixed_collisions unresolved")
    audit = Audit(gs, origins, promises, evidence, csv)
    evidence.progress("support", graphs=len(gs), pairs=len(audit.p.dim), by_class=audit.sizes)
    audit.prefix(cfg["prefix_max"])
    closure = audit.pure(cfg["recovery_max_t"], cfg["stability_limit"])
    audit.controls(closure)
    return audit.counts, dict(atlas_by_n=census, empty_graph_support_size=0, unique_graphs=len(gs),
                             by_class=audit.sizes, stability=closure, diagnostics=audit.extra,
                             controls=audit.control_checks, legacy10=audit.legacy10)
