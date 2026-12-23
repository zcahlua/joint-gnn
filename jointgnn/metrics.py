"""Exact discrete reference statistics and graph-weighted neural summaries."""
from __future__ import annotations

from collections import defaultdict
from math import comb
from statistics import fmean

from .plans import as_word, balanced, covers, legal_words


def ratio(a, b):
    return a / b if b else None


def decisions(word, wanted, denied, k, *, endpoint=False):
    if not (len(word) == len(wanted) == len(denied) and word) or set(word+wanted)-set("WF"):
        raise ValueError("malformed schedule trace")
    used = 0
    for op, req, block in zip(word, wanted, denied):
        suppressed = req == "F" and used >= k and not endpoint
        if (block != str(int(suppressed))) or op != ("W" if suppressed else req):
            raise ValueError("request, block and execution do not reconcile")
        used += int(op == "F")
    if not endpoint and (used > k or word[0] != "W"):
        raise ValueError("hard cap or first-slot violation")
    return dict(calls=used, rejected=denied.count("1"), rounds=len(word),
                cap_violations=None if endpoint else max(0, used-k), over_reference_cap=max(0, used-k))


def score_row(word, requested, blocked, item, correct, k, *, endpoint=False, certificate=None):
    counts = decisions(word, requested, blocked, k, endpoint=endpoint)
    hit = covers(item.D, item.A, word)
    if item.variant == "base":
        separable = hit
    else:
        if certificate is None or certificate[word]["embedding"] != hit:
            raise ValueError("missing or inconsistent modified-graph certification")
        separable = certificate[word]["separable"]
    if correct not in range(5):
        raise ValueError("query count")
    return dict(sample=item.key, executed=word, requested=requested, blocked=blocked,
                accuracy=correct / 4, correct=correct, all_correct=int(correct == 4),
                covered=int(separable), nominal_covered=int(hit), **counts)


def aggregate(rows):
    """One graph has mass one even when averaging over all random words."""
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["sample"]].append(r)
    graphs = []
    for key, vals in by_id.items():
        def avg(name):
            return fmean(r[name] for r in vals)
        g = dict(sample=key, schedules=len(vals), accuracy=avg("accuracy"),
                 all_correct=avg("all_correct"), coverage=avg("covered"),
                 nominal_coverage=avg("nominal_covered"), calls=avg("calls"),
                 rounds=avg("rounds"), rejected=avg("rejected"),
                 covered_correct=fmean(r["accuracy"] * r["covered"] for r in vals),
                 cap_violations=avg("cap_violations") if vals[0]["cap_violations"] is not None else None,
                 over_reference_cap=avg("over_reference_cap"))
        for name in ("teacher_action_accuracy", "teacher_slot_exact", "teacher_masked_accuracy",
                     "decision_ms_per_graph", "route_target_agreement"):
            g[name] = avg(name) if vals[0].get(name) is not None else None
        graphs.append(g)
    if not graphs:
        raise ValueError("no graph predictions")
    summary = {name: fmean(g[name] for g in graphs) if graphs[0][name] is not None else None
               for name in graphs[0] if name not in {"sample", "schedules"}}
    summary.update(graphs=len(graphs), executions=len(rows),
                   accuracy_given_coverage=ratio(summary["covered_correct"], summary["coverage"]),
                   rejected_rate=summary["rejected"] / summary["rounds"],
                   violation_rate=ratio(summary["cap_violations"], summary["rounds"])
                   if summary["cap_violations"] is not None else None)
    return graphs, summary


def hindsight(rows, words):
    scores, per_word = defaultdict(dict), defaultdict(list)
    for r in rows:
        name, word = r["sample"], r["executed"]
        if word in scores[name]:
            raise ValueError("duplicate graph and word")
        scores[name][word] = r["accuracy"]
        per_word[word].append(r["accuracy"])
    if not scores or any(set(row) != set(words) for row in scores.values()):
        raise ValueError("incomplete word enumeration")
    means = {w: fmean(v) for w, v in per_word.items()}
    best = min(means, key=lambda w: (-means[w], w))
    individual = [max(s.values()) for s in scores.values()]
    return dict(graphs=len(scores), candidates=len(words), executions=len(rows),
                best_per_graph=fmean(individual), best_common=means[best],
                common_word=best, common_ties=sum(v == means[best] for v in means.values()))


def reference(items, panel, unit, structures):
    """No fitted scores enter. The planner bounds here are for the two actual histograms."""
    if panel.variant != "base" or unit.track != "uniform":
        raise ValueError("formula requires the complete unmodified uniform stratum")
    k, d, s = unit.k, panel.D-1, panel.slack
    if len({item.A for item in items}) != comb(d, k):
        raise ValueError("incomplete population")
    words = legal_words(panel.rounds, k, exact=True)
    coverage = [[int(covers(panel.D, item.A, word)) for word in words] for item in items]
    chosen = words.index(as_word(d+s, balanced(d+s, k)))
    C = sum(row[chosen] for row in coverage)
    if max(map(sum, zip(*coverage))) != C:
        raise AssertionError("balanced reference mismatch")
    denom = 1 + s // k
    out = dict(graphs=len(items), d=d, k=k, slack=s, matched_cap=k,
               K=k-1+(d-k+1+denom-1)//denom, C=C, balanced=words[chosen],
               fixed_optimal=0.5+C/(2*len(items)), online_optimal=1.)
    for family, key in (("initial", "histogram0"), ("preview", "histogram1")):
        groups = defaultdict(list)
        for obj, row in zip(structures, coverage):
            groups[getattr(obj, key)].append(row)
        wins = sum(max(map(sum, zip(*grp))) for grp in groups.values())
        out.update({family+"_hist_classes": len(groups),
                    family+"_hist_largest_class": max(map(len, groups.values())),
                    family+"_hist_ceiling": 0.5+wins/(2*len(items))})
    return out
