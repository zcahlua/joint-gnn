"""Independent post-run checks. Rebuild denominators, scores and budgets without PyTorch."""
from __future__ import annotations

import json
import math
import random
from statistics import fmean
from collections import defaultdict
from functools import lru_cache

from .graphs import build_structure, population
from .io import csv_rows, get
from .metrics import aggregate, hindsight, score_row
from .plans import (FIXED, LEARNED, METHODS, REGIMES, demands, exact_slots, fit_key, fixed_word,
                    legal_words, seed_for, target)


def ensure(ok, *context):
    if not ok:
        raise ValueError(f"Trace audit failed: {context}")


def number(expected, observed):
    if expected is None:
        return observed in ("", None)
    if isinstance(expected, str):
        return str(observed) == expected
    if type(expected) in (bool, int, float):
        return observed not in ("", None) and math.isclose(float(expected), float(observed),
                                                             abs_tol=1e-12, rel_tol=1e-11)
    return observed == expected


def check_values(raw, expected, where):
    for field, value in expected.items():
        ensure(field in raw and number(value, raw[field]), where, field, raw.get(field), value)


@lru_cache(maxsize=2048)
def structure_info(g):
    obj = build_structure(g)
    return len(obj.distance), len(obj.left), obj.histogram0, obj.histogram1


def verify_selection(root, cfg, unit):
    rows = csv_rows(root / "selection.csv")
    selected = get(root / "selection.json")
    candidates = list(exact_slots(cfg["val_D"]-1, unit.k))
    ensure(len(rows) == 2*len(candidates), "search size", unit.key)
    for regime in REGIMES:
        scores = {}
        for r in rows:
            if r["regime"] != regime:
                continue
            slot = tuple(map(int, r["suffix"].split()))
            n = int(r["val_edges"])
            c = int(r["val_correct"])
            ensure(n == 4 * len(demands(unit, cfg["val_D"], "val")) and 0 <= c <= n
                   and number(c/n, r["val_acc"]), "validation denominator or score", slot)
            ensure(r["fit"] == fit_key(regime, "selected", slot), "fit mismatch", slot)
            if regime == "refit":
                fit = get(root / "fits" / r["fit"] / "done.json")
                ensure(fit["val_correct"] == c and fit["val_edges"] == n, "fit score", slot)
            scores[slot] = c
        ensure(sorted(scores) == candidates, "validation grid", unit.key, regime)
        winner = min(scores, key=lambda s: (-scores[s], s))
        check_values(selected[regime], dict(suffix=list(winner), candidates=len(candidates),
                     val_correct=scores[winner], fit=fit_key(regime, "selected", winner)), "winner")


def verify_one(row, item, panel, unit, method, cert):
    word = row["executed"]
    scores = row["logits"]
    labels = row["labels"]
    ensure(len(word) == panel.rounds and len(scores) == 4 and all(map(math.isfinite, scores)),
           item.key, "length or logits")
    ensure(tuple(labels) == item.labels and tuple(map(tuple, row["queries"])) == item.queries,
           item.key, "B or E*")
    correct = sum(int((a >= 0) == bool(b)) for a, b in zip(scores, labels))
    expected = score_row(word, row["requested"], row["blocked"], item, correct, unit.k,
                         endpoint=method == "joint", certificate=cert)
    P, witnesses, h0, h1 = structure_info(item.g)
    expected.update(pairs=P, witnesses_per_round=witnesses, joint_witnesses=witnesses*word.count("F"))
    times = row["decision_batch_ms"]
    ensure(len(times) == panel.rounds and all(math.isfinite(t) and t >= 0 for t in times),
           item.key, "decision times")
    expected["decision_ms_per_graph"] = sum(times) / row["batch"]
    if method in LEARNED and not panel.slack:
        wanted, blocked = row["teacher_requested"], row["teacher_blocked"]
        ideal = target(item.D, item.A)
        ensure(len(wanted) == len(blocked) == len(word), item.key, "teacher")
        masked = "".join(a if b == "0" else "W" for a, b in zip(wanted, blocked))
        for field, observation in (("teacher_action_accuracy", wanted), ("teacher_masked_accuracy", masked),
                                    ("route_target_agreement", word)):
            expected[field] = sum(x == y for x, y in zip(observation[1:], ideal[1:])) / (len(word)-1)
        expected["teacher_slot_exact"] = int(wanted == ideal)
    check_values(row, expected, item.key)
    return h0, h1


def verify_traces(root, folder, cfg, unit, panel, rows, graph_rows):
    items = {s.key: s for s in population(unit, panel, "test")}
    main = panel.variant == "base" and panel.D == cfg["val_D"]+1
    selected = get(root / "selection.json")
    cert = defaultdict(dict)
    if panel.variant != "base":
        for c in csv_rows(folder / "modified_graphs.csv"):
            cert[c["sample"]][c["word"]] = {k: c[k] == "True" for k in ("embedding", "separable")}
        required = set(legal_words(panel.rounds, unit.k)) | {"F"*panel.rounds}
        ensure(set(cert) == set(items) and all(set(a) == required for a in cert.values()),
               "topology certificates", unit.key, panel.key)
    bulk = defaultdict(list)
    hist = {}
    words_by_sample = defaultdict(set)
    exact = set(legal_words(panel.rounds, unit.k, exact=True))
    graph_index = {(r["regime"], r["method"], r["sample"]): r for r in graph_rows}
    ensure(len(graph_index) == len(graph_rows), "duplicate graph record")
    rng = random.Random(seed_for("random-test", unit.key, panel.key))
    random_words = {s: fixed_word("random", panel, unit.k, rng=rng) for s in items}
    with (folder / "predictions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            key = regime, method = r["regime"], r["method"]
            name, word = r["sample"], r["executed"]
            check_values(r, dict(unit=unit.key, panel=panel.key, seed=unit.seed, track=unit.track,
                                 k=unit.k, D=panel.D, slack=panel.slack, variant=panel.variant), "panel")
            z = items[name]
            h0, h1 = verify_one(r, z, panel, unit, method, cert.get(name))
            if method == "random":
                if regime == "frozen" and main:
                    words_by_sample[name].add(word)
                else:
                    ensure(word == random_words[name], "random stream", name)
            elif method in FIXED:
                expected = fixed_word(method, panel, unit.k, A=z.A,
                                      slots=tuple(selected[regime]["suffix"]), d0=cfg["val_D"]-1)
                ensure(word == expected, "fixed word", key, name, word, expected)
            elif method.startswith(("initial", "preview")):
                visible = h0 if method.startswith("initial") else h1
                ensure(word.count("F") == unit.k, "planner cardinality", key, name)
                ensure(hist.setdefault((key, visible), word) == word, "planner observation mismatch", key, name)
            bulk[key].append(r)
    ensure(set(bulk) == {(a, b) for a in REGIMES for b in METHODS}, "grid")
    if main:
        ensure(set(words_by_sample) == set(items) and all(v == exact for v in words_by_sample.values()),
               "random enumeration")
    for r in rows:
        key = regime, method = r["regime"], r["method"]
        records, summary = aggregate(bulk[key])
        ensure({g["sample"] for g in records} == set(items), "population", panel.key, key)
        check_values(r, summary, key)
        slots = tuple(selected[regime]["suffix"])
        fit = fit_key(regime, method, slots)
        ensure(r["fit"] == fit and r["checkpoint"] == get(root / "fits" / fit / "done.json")["files"]["best.pt"],
               "model cross-reference", key)
        for g in records:
            check_values(graph_index[regime,method,g["sample"]], g, key)
    if main and not panel.slack:
        changes = csv_rows(folder / "permutations.csv")
        expected = {(a,b,c) for a in REGIMES for b in METHODS for c in items}
        ensure(len(changes) == len(expected) and
               {(r["regime"],r["method"],r["sample"]) for r in changes} == expected,
               "primary permutation grid", unit.key)
        original = {(a,b,r["sample"],r["executed"]) for (a,b),values in bulk.items() for r in values}
        for r in changes:
            key = (r["regime"],r["method"],r["sample"],r["original"])
            ensure(key in original and int(r["changed_schedule"]) == int(r["original"] != r["relabelled"])
                   and 0 <= int(r["changed_predictions"]) <= 4 and math.isfinite(float(r["max_logit_change"])),
                   "permutation record", key)
    if main:
        comparisons = []
        with (folder / "hindsight.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                verify_one(row, items[row["sample"]], panel, unit, "random", None)
                comparisons.append(row)
        ensure({r["sample"] for r in comparisons} == set(items), "hindsight population")
        check_values(get(folder / "hindsight.json"), hindsight(comparisons, legal_words(panel.rounds,unit.k)),
                     "hindsight")


def verify_timing(folder, unit, panel, cfg, table):
    rows = csv_rows(folder / "passes.csv")
    items = {s.key:s for s in population(unit,panel,"test")}
    groups = defaultdict(list)
    for r in rows:
        key = (r["regime"],r["method"])
        word = r["word"]
        sample = items[r["sample"]]
        P,L,_,_ = structure_info(sample.g)
        ensure(set(word) <= {"W","F"} and len(word) == panel.rounds and
               ((key[1] == "joint" and word == "F"*panel.rounds) or
                (key[1] != "joint" and word.startswith("W") and word.count("F") <= unit.k)),
               "timing word", key)
        check_values(r, dict(pairs=P,calls=word.count("F"),unit=unit.key,panel=panel.key,
                             marginal_witnesses=L*len(word),joint_witnesses=L*word.count("F"),
                             graph_rounds=len(word),combined_ms=float(r["preprocess_ms"])+float(r["inference_ms"])),
                     "timing pass")
        ensure(float(r["linear_macs"]) > 0 and 0 <= int(r["extra_allocated_bytes"]) <= int(r["peak_allocated_bytes"])
               and all(math.isfinite(float(r[q])) and float(r[q]) >= 0
                       for q in ("preprocess_ms","inference_ms","combined_ms")),
               "timing values", key)
        groups[key].append(r)
    ensure(set(groups) == set(table), "timing groups")
    for key, passes in groups.items():
        ensure(sorted(int(r["rep"]) for r in passes) == list(range(cfg["timing_repeats"])),
               "timing repetition IDs", key)
        expected = dict(repeats=len(passes),warmups=cfg["timing_warmup"],batch=1,
                        distinct_graphs=len({r["sample"] for r in passes}),
                        peak_allocated_bytes=max(int(r["peak_allocated_bytes"]) for r in passes),
                        extra_allocated_bytes=max(int(r["extra_allocated_bytes"]) for r in passes))
        for field in ("inference_ms","combined_ms","preprocess_ms"):
            values = sorted(float(r[field]) for r in passes)
            for p,suffix in ((.5,"_median"),(.95,"_p95")):
                pos = p*(len(values)-1)
                lo, hi = math.floor(pos), math.ceil(pos)
                expected[field+suffix] = values[lo]+(pos-lo)*(values[hi]-values[lo])
        for field in ("linear_macs","calls","rejected","marginal_witnesses","joint_witnesses"):
            expected["mean_"+field] = fmean(float(r[field]) for r in passes)
        check_values(table[key],expected,("timing summary",key))
