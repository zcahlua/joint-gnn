"""Synchronized batch-one timing on the primary stratum. One GPU only."""
from __future__ import annotations

import random
import time
from statistics import fmean

import torch

from .batch import pack
from .evaluate import selection
from .graphs import population
from .io import checked, csv_file, progress, publish
from .neural import rollout, sync
from .plans import METHODS, REGIMES, Panel, panels, seed_for
from .train import fitted, interventions


def percentile(values, p):
    vals = sorted(values)
    x = (len(vals)-1) * p
    i = int(x)
    return vals[i] + (x-i) * (vals[min(i+1, len(vals)-1)]-vals[i])


def linear_macs(exe, policy, x, out, rounds, method):
    """Counting each dense multiply-accumulate as one. Other work is reported separately."""
    def dense(seq):
        return sum(layer.in_features * layer.out_features for layer in seq
                   if isinstance(layer, torch.nn.Linear))

    total = x.P * (rounds * sum(dense(block) for block in
                       [exe.left, exe.right, exe.global_score, exe.update]) + dense(exe.head))
    total += sum(out.joint_witnesses) * dense(exe.joint)
    if method.startswith("online"):
        total += x.P * (rounds - 1) * dense(policy.local)
    elif policy is not None:
        total += len(x.histogram(policy.preview)[0]) * dense(policy.embed)
        total += x.size * (rounds - 1) * dense(policy.score)
    return total


@torch.no_grad()
def profile(exe, policy, unit, panel, cfg, method, slots, items, device):
    schedule = random.Random(seed_for("random-time", unit.key, panel.key))
    order = list(range(len(items)))
    random.Random(seed_for("graph-order", unit.key, panel.key)).shuffle(order)
    rows = []
    for rep in range(-cfg["timing_warmup"], cfg["timing_repeats"]):
        item = items[order[rep % len(items)]]
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        t0 = time.perf_counter_ns()
        x, y = pack([item], device, fresh=True)
        sync(device)
        t1 = time.perf_counter_ns()
        words = interventions(method, panel, unit, [item], cfg, slots, schedule)
        out = rollout(exe, policy, x, method, panel.rounds, unit.k, words=words)
        logits = exe.read(out.h, y)
        sync(device)
        t2 = time.perf_counter_ns()
        peak = torch.cuda.max_memory_allocated(device)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("non-finite timing logits")
        if rep >= 0:
            word = out.executed[0]
            rows.append(dict(rep=rep, sample=item.key, pairs=x.P, word=word,
                        calls=word.count("F"), rejected=out.blocked[0].count("1"),
                        graph_rounds=panel.rounds, linear_macs=linear_macs(exe, policy, x, out,
                                                                         panel.rounds, method),
                        marginal_witnesses=x.marginal.left.numel() * panel.rounds,
                        joint_witnesses=sum(out.joint_witnesses), peak_allocated_bytes=peak,
                        extra_allocated_bytes=peak-before, preprocess_ms=(t1-t0)/1e6,
                        inference_ms=(t2-t1)/1e6, combined_ms=(t2-t0)/1e6))
        del x, y, out, logits
    stats = dict(repeats=len(rows), warmups=cfg["timing_warmup"], batch=1,
                 distinct_graphs=len({r["sample"] for r in rows}),
                 peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
                 extra_allocated_bytes=max(r["extra_allocated_bytes"] for r in rows))
    for field in ("inference_ms", "combined_ms", "preprocess_ms"):
        vals = [r[field] for r in rows]
        stats[field + "_median"] = percentile(vals, .5)
        stats[field + "_p95"] = percentile(vals, .95)
    for field in ("linear_macs", "calls", "rejected", "marginal_witnesses", "joint_witnesses"):
        stats["mean_" + field] = fmean(r[field] for r in rows)
    return rows, stats


def time_unit(root, cfg, unit, device, *, extended=False):
    checked(root, "training.json")
    to_run = panels(cfg) if extended else [Panel(cfg["val_D"] + 1)]
    for panel in to_run:
        folder = root / "timing" / panel.key
        if checked(folder, "done.json", required=False):
            continue
        items = population(unit, panel, "test")
        all_rows, table = [], []
        for regime in REGIMES:
            for method in METHODS:
                progress(f"{unit.key} {panel.key} · timing {regime} {method}")
                slots = selection(root, method, regime)
                exe, policy = fitted(root, cfg, unit, regime, method, slots, device)
                rows, summary = profile(exe, policy, unit, panel, cfg, method, slots, items, device)
                meta = dict(unit=unit.key, track=unit.track, k=unit.k, seed=unit.seed,
                            panel=panel.key, regime=regime, method=method)
                all_rows.extend(dict(**meta, **row) for row in rows)
                table.append(dict(**meta, **summary))
                del exe, policy
        csv_file(folder / "passes.csv", all_rows)
        csv_file(folder / "summary.csv", table)
        publish(folder, "done.json", ["passes.csv", "summary.csv"],
                unit=unit.key, panel=panel.key, passes=len(all_rows))
