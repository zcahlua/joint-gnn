"""Test-time panels. No model fitting or test-set model selection in this module."""
from __future__ import annotations

import random
import time

import torch

from .batch import pack
from .graphs import build_structure, permute, population, symbolic_success
from .io import (atomic, checked, csv_file, digest, encode, get, progress, publish, put)
from .metrics import aggregate, hindsight, reference, score_row
from .neural import graph_losses, rollout
from .plans import (LEARNED, METHODS, REGIMES, fit_key, legal_words, panels, seed_for,
                    target)
from .train import chunks, fitted, interventions


def certificates(directory, items, panel, k):
    if panel.variant == "base":
        return {}
    hosts = legal_words(panel.rounds, k) + ("F" * panel.rounds,)
    verified = {}
    for item in items:
        path = directory / f"{item.key}.json"
        if not path.exists():
            body = dict(sample=item.key, steps=panel.rounds, words=symbolic_success(item, words=hosts))
            put(path, {"data": body, "sha256": digest(body)})
        check = get(path)
        body = check["data"]
        if (digest(body) != check["sha256"] or body["sample"] != item.key
                or body["steps"] != panel.rounds or set(body["words"]) != set(hosts)):
            raise ValueError("certificate corruption")
        verified[item.key] = body["words"]
    return verified


def agreement(a, b):
    if not (len(a) == len(b) and len(a) > 1):
        raise ValueError("invalid action sequence")
    return sum(x == y for x, y in zip(a[1:], b[1:])) / (len(a)-1)


def details(row, teacher, item, panel, method, index):
    if method not in LEARNED or panel.slack != 0:
        return
    expected = target(item.D, item.A)
    request, blocked = teacher.requested[index], teacher.blocked[index]
    masked = "".join(op if gate == "0" else "W" for op, gate in zip(request, blocked))
    row.update(teacher_requested=request, teacher_blocked=blocked,
               teacher_action_accuracy=agreement(request, expected), teacher_slot_exact=int(request == expected),
               teacher_masked_accuracy=agreement(masked, expected),
               route_target_agreement=agreement(row["executed"], expected))


def row_from_output(x, out, item, logits, q, correct, k, method, certs):
    word = out.executed[q]
    row = score_row(word, out.requested[q], out.blocked[q], item, int(correct[q]), k,
                    endpoint=method == "joint", certificate=certs.get(item.key))
    scores = logits[q]
    spread = max(scores) - min(scores)
    miss = item.variant == "base" and not row["covered"]
    row.update(labels=item.labels, queries=item.queries, logits=scores, pairs=x.sizes[q],
               numerical_alert=int(miss and (row["correct"] != 2 or spread > 1e-5
                                            or min(scores) < 0 <= max(scores))),
               tied_logit_spread=spread if miss else None, batch=x.size,
               witnesses_per_round=x.parts[q].left.numel(),
               joint_witnesses=x.parts[q].left.numel()*word.count("F"),
               decision_batch_ms=out.decisions_ms,
               decision_ms_per_graph=sum(out.decisions_ms) / x.size)
    return row


def equivariance(exe, policy, x, y, out, logits, method, words, items, unit, panel, device):
    """One independent relabelling per graph, paired by query, never an extra example."""
    moved, mapping = zip(*(permute(item, random.Random(seed_for("equiv", unit.key, item.key)))
                           for item in items))
    xx, yy = pack(moved, device)
    other = rollout(exe, policy, xx, method, panel.rounds, unit.k, words=words)
    logits2 = exe.read(other.h, yy)
    aligned = logits2.gather(1, torch.tensor(mapping, device=device))
    if not torch.isfinite(aligned).all().item():
        raise FloatingPointError("non-finite permutation logits")
    diff = (aligned - logits).abs().max(1).values.tolist()
    changed = ((aligned >= 0) != (logits >= 0)).sum(1).tolist()
    return [dict(sample=z.key, max_logit_change=diff[q], changed_predictions=changed[q],
                 original=out.executed[q], relabelled=other.executed[q],
                 changed_schedule=int(out.executed[q] != other.executed[q]))
            for q, z in enumerate(items)]


@torch.no_grad()
def score(exe, policy, unit, panel, cfg, method, slots, items, certs, device,
          *, override=None, check_permutation=False):
    rows, eq = [], []
    rng = random.Random(seed_for("random-test", unit.key, panel.key))
    for vec in chunks(items, cfg["batch"]):
        x, y = pack(vec, device)
        start_plan = time.perf_counter_ns()
        words = (interventions(method, panel, unit, vec, cfg, slots, rng) if override is None
                 else [override] * x.size)
        input_ms = (time.perf_counter_ns()-start_plan) / 1e6 if method not in LEARNED else 0.
        out = rollout(exe, policy, x, method, panel.rounds, unit.k, words=words, clock=True)
        out.decisions_ms[0] += input_ms
        logits, _ = graph_losses(exe, out, y)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("non-finite test logit")
        correct = ((logits >= 0) == y.label.bool()).sum(1).tolist()
        values = logits.tolist()
        # The scored rollout has already finished. This pass is never used for predictions.
        teacher = None
        if method in LEARNED and panel.slack == 0:
            teacher = rollout(exe, policy, x, method, panel.rounds, unit.k,
                              teacher=[target(item.D, item.A) for item in vec])
        for q, item in enumerate(vec):
            row = row_from_output(x, out, item, values, q, correct, unit.k, method, certs)
            details(row, teacher, item, panel, method, q)
            rows.append(row)
        if check_permutation:
            eq.extend(equivariance(exe, policy, x, y, out, logits, method, words, vec,
                                   unit, panel, device))
    return rows, eq


def selection(root, method, regime):
    if method != "selected":
        return None
    return tuple(get(root / "selection.json")[regime]["suffix"])


def panel_folder(root, panel):
    return root / "evaluation" / panel.key


def describe(root, regime, method, slots):
    key = fit_key(regime, method, slots)
    rec = get(root / "fits" / key / "done.json")
    return dict(fit=key, checkpoint=rec["files"]["best.pt"], executor_parameters=rec["executor_parameters"],
                router_parameters=rec["router_parameters"], best_epoch=rec["best_epoch"],
                fixed_suffix=" ".join(map(str, slots)) if slots is not None else None,
                reference_only=int(method in ("joint", "oracle")))


def score_panel(root, cfg, unit, panel, device):
    folder = panel_folder(root, panel)
    old = checked(folder, "done.json", required=False)
    if old:
        return old
    folder.mkdir(parents=True, exist_ok=True)
    info = dict(unit=unit.key, track=unit.track, k=unit.k, seed=unit.seed, panel=panel.key,
                D=panel.D, slack=panel.slack, variant=panel.variant)
    items = population(unit, panel, "test")
    certs = certificates(root.parent.parent / "symbolic", items, panel, unit.k)
    small = panel.variant == "base" and panel.D == cfg["val_D"]+1
    primary = small and panel.slack == 0
    summaries, scores, permutations, exceptions, extra = [], [], [], [], []
    if certs:
        proof = [dict(sample=ident, word=w, **cert) for ident, group in certs.items()
                 for w, cert in group.items()]
        csv_file(folder / "modified_graphs.csv", proof)
        extra.append("modified_graphs.csv")
    if panel.variant == "base" and unit.track == "uniform":
        bounds = reference(items, panel, unit, [build_structure(item.g) for item in items])
        if any(info[key] != bounds[key] for key in ("k", "slack")):
            raise ValueError("theory panel identity mismatch")
        put(folder / "theory.json", {**info, **bounds})
        extra.append("theory.json")
    if small:
        progress(f"{unit.key} {panel.key} · frozen all legal words")
        words = legal_words(panel.rounds, unit.k)
        frozen, _ = fitted(root, cfg, unit, "frozen", "random", None, device)
        all_rows = []
        with atomic(folder / "hindsight.jsonl") as f:
            for w in words:
                part, _ = score(frozen, None, unit, panel, cfg, "random", None, items, certs,
                                device, override=w)
                for row in part:
                    f.write(encode(row) + "\n")
                    if row["numerical_alert"]:
                        exceptions.append(dict(context="hindsight", **row))
                all_rows.extend(part)
        put(folder / "hindsight.json", dict(**info, **hindsight(all_rows, words)))
        extra.extend(("hindsight.jsonl", "hindsight.json"))
        exact_random = [r for r in all_rows if r["calls"] == unit.k]
        del frozen, all_rows
    progress(f"{unit.key} {panel.key} · {len(items)} graphs · {len(METHODS)} policies × 2")
    with atomic(folder / "predictions.jsonl") as f:
        for regime in REGIMES:
            for method in METHODS:
                meta = dict(**info, regime=regime, method=method)
                slots = selection(root, method, regime)
                exact = small and regime == "frozen" and method == "random"
                if exact:
                    rows = exact_random
                    eq = []
                    if primary:
                        exe, policy = fitted(root, cfg, unit, regime, method, slots, device)
                        _, eq = score(exe, policy, unit, panel, cfg, method, slots, items, certs,
                                      device, check_permutation=True)
                        del exe, policy
                else:
                    exe, policy = fitted(root, cfg, unit, regime, method, slots, device)
                    rows, eq = score(exe, policy, unit, panel, cfg, method, slots, items, certs,
                                     device, check_permutation=primary)
                    del exe, policy
                graphs, metrics = aggregate(rows)
                if len(graphs) != len(items):
                    raise ValueError("incomplete graph denominators")
                for r in rows:
                    f.write(encode(dict(**meta, **r)) + "\n")
                    if r["numerical_alert"]:
                        exceptions.append(dict(context=f"{regime}-{method}", **r))
                for r in eq:
                    if r["changed_predictions"] or r["changed_schedule"] or r["max_logit_change"] > 1e-5:
                        exceptions.append(dict(context=f"equiv-{regime}-{method}", **r))
                permutations.extend(dict(**meta, **r) for r in eq)
                scores.extend(dict(**meta, **g) for g in graphs)
                summaries.append(dict(**meta, **describe(root, regime, method, slots), **metrics,
                                      random_expectation=int(exact)))
    if primary:
        csv_file(folder / "permutations.csv", permutations)
        extra.append("permutations.csv")
    put(folder / "alerts.json", exceptions)
    csv_file(folder / "graphs.csv", scores)
    csv_file(folder / "summary.csv", summaries)
    return publish(folder, "done.json", ["graphs.csv", "summary.csv", "predictions.jsonl",
                   "alerts.json"] + extra, **info, graphs=len(items), alerts=len(exceptions),
                   symbolic_disagreements=sum(c["separable"] != c["embedding"]
                       for group in certs.values() for c in group.values()))


def evaluate_unit(root, cfg, unit, device):
    checked(root, "training.json")
    results = [score_panel(root, cfg, unit, p, device) for p in panels(cfg)]
    return publish(root, "evaluation.json",
                   [f"evaluation/{p.key}/done.json" for p in panels(cfg)],
                   panels=len(results), alerts=sum(r["alerts"] for r in results))
