"""E1 finite-state exploration, direct embedding reference, and causal rollouts."""
from dataclasses import dataclass
from itertools import combinations, product
from math import comb

from . import e1_decoder as decoder
from .core import Pairs, components, edges, require
from .e1_graphs import bfs_labels, schedule_graph
from .e1_replay import compressed, csv_writer, write_line


def words(n):
    for k in range(n + 1):
        for a in product("WF", repeat=k):
            yield "".join(a)


def embeddings(demand, host):
    """Literal position combinations, independent of the rank and prefix algorithms."""
    d = "W" + demand[1:] if demand else ""
    v = "W" + host[1:] if host else ""
    for positions in combinations(range(1, len(v) + 1), len(d)):
        if all(letter == "W" or v[i - 1] == "F" for letter, i in zip(d, positions)):
            yield positions


def rank(demand, host):
    j = 0
    for symbol in host:
        if j < len(demand) and (not j or demand[j] == "W" or symbol == "F"):
            j += 1
    return j


def advance(demand, lengths, symbol):
    # Every prefix is a set of allowed lengths. Empty and skipped matches persist.
    return lengths.union(j + 1 for j in lengths if j < len(demand)
                         and (j == 0 or symbol == "F" or demand[j] == "W"))


@dataclass
class Search:
    states: list
    shortest: list
    parents: list
    successors: list
    missing: int

    def follow(self, word):
        i = 0
        for a in word:
            i = self.successors[i][a]
            if i is None:
                return None
        return i


def bfs(start, update, demand, limit):
    """Enumerate the reachable product, including loops on stable states."""
    initial = (start, frozenset([0]))
    states, shortest, parents, successors = [initial], [""], [None], []
    seen = {initial: 0}
    missing = 0
    # Appending to this FIFO list while iterating gives breadth-first order.
    for i, (value, lengths) in enumerate(states):
        row = {}
        for a in "WF":
            new = (update(value, a), advance(demand, lengths, a))
            if new not in seen:
                if len(states) >= limit:
                    row[a] = None
                    missing += 1
                    continue
                seen[new] = len(states)
                states.append(new)
                parents.append((i, a))
                shortest.append(shortest[i] + a)
            row[a] = seen[new]
        successors.append(row)
    return Search(states, shortest, parents, successors, missing)


def rollout(p, rounds):
    s = decoder.initial(len(p.dim))
    actions = []
    results = []
    for t in range(1, rounds + 1):
        a, bit = decoder.choose(s)
        actions.append(dict(round=t, prior_phase=s.phase, prior_or=bit, action=a))
        s = decoder.step(p, s, a)
        results.append(s)
    return actions, results


def predictions(p, state, labels):
    roots = [p.index[0][edge] for edge in labels]
    return [(int(not state.marks[i]), int(not state.marks[p.rev[i]])) for i in roots]


def expected_answers(labels, covered):
    return [(v, v) if covered else (1, 1) for v in labels.values()]


def partitions_ok(keys, labels, covered):
    return all((keys[i] == keys[j]) == (not covered or labels[i] == labels[j])
               for i, j in combinations(range(len(keys)), 2))


def report_failure(evidence, g, demand, labels, word, check, details):
    """Rebuild exact records on adjacency and run the decoder on those rebuilt rows."""
    replay, path = evidence.get(("schedule", demand), [g], (word,))
    roots = [replay.index[0][e] for e in labels]
    oriented = replay.oriented(word, roots)
    keys = [tuple(sorted(z)) for z in oriented]
    s = decoder.initial(len(replay.dim))
    states = []
    for a in word:
        action, bit = decoder.choose(s)
        s = decoder.step(replay, s, a)
        states.append(dict(prior_action=action, prior_or=bit, applied=a, phase=s.phase,
                           marks=[(i, q) for i, q in enumerate(s.marks) if q],
                           fresh=[i for i, q in enumerate(s.fresh) if q]))
    covered = rank(demand, word) == len(demand)
    answers = predictions(replay, s, labels)
    evidence.log(dict(check=check, demand=demand, word=word, details=details, replay=path,
                      roots=roots, labels=[(*e, y) for e, y in labels.items()],
                      replay_colours_both=oriented, replay_answers_both=answers,
                      replay_partition_ok=partitions_ok(keys, list(labels.values()), covered),
                      replay_decoder_ok=answers == expected_answers(labels, covered),
                      replay_actions_and_decoder=states), failure=True)


def check_states(demand, g, p, labels, tree, mode, transitions, evidence):
    is_decoder = mode == "decoder"
    failures = 0
    label_values = list(labels.values())
    roots = [p.index[0][e] for e in labels]
    for i, ((value, matched), word) in enumerate(zip(tree.states, tree.shortest)):
        covered = len(demand) in matched
        record = dict(demand=demand, mode=mode, id=i, parent=tree.parents[i], word=word,
                      matched=sorted(matched), successors=tree.successors[i], covered=covered)
        if is_decoder:
            answers = predictions(p, value, labels)
            ok = answers == expected_answers(labels, covered)
            a, bit = decoder.choose(value)
            # Independently evaluate the prescribed Boolean function on the
            # previous state, including off-policy histories and stale pulses.
            if value.phase == 0:
                expected_bit, take = None, False
            elif value.phase == 1:
                count = sum(h == 0 and c == 2 and z == 3 for h, c, z, _ in value.signatures)
                expected_bit, take = bool(count), count == 0
            else:
                take = any(value.marks[j] == 2 and value.fresh[j]
                           for j, sig in enumerate(value.signatures) if sig[0] == 2)
                expected_bit = take
            ok = ok and (a == "F") == take and bit == expected_bit
            record.update(phase=value.phase, answers_both=answers, prior_or=bit, policy=a,
                          expected_or=expected_bit, expected_action="F" if take else "W")
        else:
            keys = [p.key(value, j) for j in roots]
            ok = partitions_ok(keys, label_values, covered)
            record.update(keys=keys)
        ok = ok and max(matched) == rank(demand, word)
        record.update(valid=ok)
        write_line(transitions, record)
        if not ok:
            failures += 1
            report_failure(evidence, g, demand, labels, word, mode, record)
    if tree.missing:
        evidence.log(dict(check="state_limit", demand=demand, mode=mode,
                          reached=len(tree.states), omitted_transitions=tree.missing), failure=False)
    return failures


def check_embeddings(demand, g, p, labels, part, host_max, fp, evidence):
    comparisons = failures = total = skipped = 0
    for v in words(host_max):
        physical = list(embeddings(demand, v))
        greedy = rank(demand, v)
        i = part.follow(v)
        covered = bool(physical)
        ok = covered == (greedy == len(demand))
        partition_split = None
        if i is None:
            skipped += 1
        else:
            value, matched = part.states[i]
            ok = ok and max(matched) == greedy
            partition_split = len({p.key(value, p.index[0][e]) for e in labels}) > 1
            # A terminal-key discrepancy is counted once at the offending reachable
            # state, where the shortest witness and expanded replay are retained.
        comparisons += 1
        total += len(physical)
        row = dict(demand=demand, word=v, positions=physical, rank=greedy,
                   partition_state=i, partition_split=partition_split, rank_ok=ok,
                   terminal_ok=None if i is None else covered == partition_split)
        write_line(fp, row)
        if not ok:
            failures += 1
            report_failure(evidence, g, demand, labels, v, "embedding", row)
    return comparisons, failures, total, skipped


def check_online(demand, g, p, labels, actions, results, online, evidence):
    actual = "".join(a["action"] for a in actions)
    desired = demand.ljust(len(actual), "W")
    wrong = 0
    for t, (a, b) in enumerate(zip(actual, desired), 1):
        if a != b:
            wrong += 1
            report_failure(evidence, g, demand, labels, actual[:t], "online_action",
                           dict(round=t, expected=b, observed=actions[t - 1]))
    terminal = {}
    for t in (len(demand), len(actual)):
        answers = predictions(p, results[t - 1], labels)
        terminal[str(t)] = answers
        if answers != expected_answers(labels, True):
            wrong += 1
            report_failure(evidence, g, demand, labels, actual[:t], "online_answers",
                           dict(round=t, answers=answers))
    write_line(online, dict(demand=demand, n=len(g), edges=edges(g), actions=actions,
                            actual=actual, expected=desired, calls=actual.count("F"),
                            budget=demand.count("F"), labels=[(*e, v) for e, v in labels.items()],
                            answers_both=terminal, violations=wrong))
    return len(actual) + len(terminal), wrong


def schedule(cfg, out, stack, evidence):
    transitions = stack.enter_context(compressed(out / "transitions.jsonl.gz"))
    emb = stack.enter_context(compressed(out / "embeddings.jsonl.gz"))
    online = stack.enter_context((out / "online.jsonl").open("x", encoding="utf-8"))
    csv = csv_writer(stack, out, "schedules.csv",
                     "D k demand n pairs partition_states partition_transitions partition_missing "
                     "partition_violations decoder_states decoder_transitions decoder_missing "
                     "decoder_violations hosts embeddings host_partition_skipped embedding_violations "
                     "online_checks online_violations")
    table = [dict(check=kind, graphs=0, comparisons=0, violations=0, unresolved=0)
             for kind in ("schedule", "decoder")]
    totals = dict(hosts=0, embeddings=0, host_partition_skipped=0, online_checks=0,
                  partition_states=0, decoder_states=0, partition_omitted=0, decoder_omitted=0)
    for D in range(2, cfg["demand_max_d"] + 1):
        for suffix in product("WF", repeat=D - 1):
            u = "W" + "".join(suffix)
            A = tuple(j for j, a in enumerate(u, 1) if a == "F")
            g = schedule_graph(D, A)
            p = Pairs([g])
            part = bfs(p.base, p.step, u, cfg["state_limit"])
            dec = bfs(decoder.initial(len(p.dim)), lambda s, a: decoder.step(p, s, a),
                      u, cfg["state_limit"])
            actions, results = rollout(p, D + 3)
            # Query selection and labels are computed only after the updates.
            labels = bfs_labels(g)
            if (len(g) != 5 * (D + 1 + len(A)) or max(map(len, g)) > 6
                    or len(list(components(g))) != 1 or any(g[x] & g[y] for x, y in edges(g))
                    or len(labels) != 4 or sum(labels.values()) != 2):
                report_failure(evidence, g, u, labels, "", "construction", dict(D=D, A=A))
                raise AssertionError("Invalid E1 schedule graph " + u)
            pf = check_states(u, g, p, labels, part, "partition", transitions, evidence)
            df = check_states(u, g, p, labels, dec, "decoder", transitions, evidence)
            hosts, ef, embs, skipped = check_embeddings(u, g, p, labels, part, cfg["host_max_len"],
                                                        emb, evidence)
            online_checks, of = check_online(u, g, p, labels, actions, results, online, evidence)
            for row, tree, n, failures in ((table[0], part, hosts, pf + ef),
                                           (table[1], dec, online_checks, df + of)):
                row["graphs"] += 1
                row["comparisons"] += len(tree.states) + n
                row["violations"] += failures
                row["unresolved"] += int(bool(tree.missing))
            for mode, tree in (("partition", part), ("decoder", dec)):
                totals[mode + "_states"] += len(tree.states)
                totals[mode + "_omitted"] += tree.missing
            totals["hosts"] += hosts
            totals["embeddings"] += embs
            totals["host_partition_skipped"] += skipped
            totals["online_checks"] += online_checks
            csv(dict(D=D, k=len(A), demand=u, n=len(g), pairs=len(p.dim),
                     partition_states=len(part.states), partition_transitions=2 * len(part.states),
                     partition_missing=part.missing, partition_violations=pf,
                     decoder_states=len(dec.states), decoder_transitions=2 * len(dec.states),
                     decoder_missing=dec.missing, decoder_violations=df, hosts=hosts,
                     embeddings=embs, host_partition_skipped=skipped, embedding_violations=ef,
                     online_checks=online_checks, online_violations=of))
            evidence.progress("demand", D=D, demand=u, graphs=table[0]["graphs"],
                              partition_states=len(part.states), decoder_states=len(dec.states),
                              unresolved=[r["unresolved"] for r in table])
    # For fixed positions, the first matched host symbol is free. Each of
    # the D-1 remaining slots permits (W,W), (W,F), or (F,F) across the two
    # words. The other host slots are unconstrained.
    d_max, h_max = cfg["demand_max_d"], cfg["host_max_len"]
    expected_graphs = (1 << d_max) - 2
    expected_hosts = expected_graphs * ((1 << (h_max + 1)) - 1)
    expected_embeddings = sum(comb(h, d) * 3**(d - 1) * 2**(h - d + 1)
                              for d in range(2, d_max + 1) for h in range(d, h_max + 1))
    totals.update(expected_hosts=expected_hosts, expected_embeddings=expected_embeddings)
    require(all(row["graphs"] == expected_graphs for row in table)
            and totals["hosts"] == expected_hosts and totals["embeddings"] == expected_embeddings,
            "Incomplete graph, host or embedding enumeration", totals)
    return table, totals
