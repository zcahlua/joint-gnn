"""Fitting and validation selection. This module never constructs a test graph."""
from __future__ import annotations

import math
import random
import time

import torch

from .batch import pack
from .graphs import population
from .io import atomic, checked, csv_file, history, progress, publish, put
from .neural import graph_losses, labels_from_words, new_models, objective, rollout, sync
from .plans import (FIXED, METHODS, Panel, exact_slots, fit_key, fits, fixed_word, seed_for,
                    target, train_depths)


def chunks(items, n):
    for i in range(0, len(items), n):
        yield items[i:i+n]


def interventions(method, panel, unit, items, cfg, slots, rng):
    if method not in FIXED:
        return None
    return [fixed_word(method, panel, unit.k, A=item.A if method == "oracle" else None,
                       slots=slots, d0=cfg["val_D"] - 1, rng=rng) for item in items]


def snapshot(path, data):
    with atomic(path, binary=True) as f:
        torch.save(data, f)


def load_state(path):
    # Only read the checkpoints produced locally under this run.
    return torch.load(path, map_location="cpu", weights_only=True)


def cpu_weights(model):
    return None if model is None else {k: v.detach().to("cpu", copy=True)
                                       for k, v in model.state_dict().items()}


def weights(executor, policy):
    return dict(executor=cpu_weights(executor), policy=cpu_weights(policy))


def restore(executor, policy, state):
    executor.load_state_dict(state["executor"], strict=True)
    if (state["policy"] is None) != (policy is None):
        raise ValueError("unexpected router in checkpoint")
    if policy is not None:
        policy.load_state_dict(state["policy"], strict=True)


def fitted(root, cfg, unit, regime, method, slots, device):
    key = fit_key(regime, method, slots)
    path = root / "fits" / key
    checked(path, "done.json", subset=["best.pt"])
    exe, policy = new_models(cfg, method, unit.seed, device)
    restore(exe, policy, load_state(path / "best.pt"))
    exe.eval()
    if policy is not None:
        policy.eval()
    return exe, policy


def epoch_draws(train, cfg, unit, epoch):
    draws = sum(map(len, train.values()))
    sampler = random.Random(seed_for("sample", unit.key, epoch))
    # Shared D inside a minibatch. Each draw has the prescribed marginal distribution.
    for offset in range(0, draws, cfg["batch"]):
        D = sampler.choice(list(train))
        yield Panel(D), [sampler.choice(train[D]) for _ in range(min(cfg["batch"], draws - offset))]


@torch.no_grad()
def validate(executor, policy, unit, cfg, method, slots, val, device):
    executor.eval()
    if policy is not None:
        policy.eval()
    panel = Panel(cfg["val_D"])
    correct, joint, graphs, work = 0, 0, 0, 0
    rng = random.Random(seed_for("random-val", unit.key))
    for items in chunks(val, cfg["batch"]):
        x, y = pack(items, device)
        words = interventions(method, panel, unit, items, cfg, slots, rng)
        out = rollout(executor, policy, x, method, panel.rounds, unit.k, words=words)
        logits, _ = graph_losses(executor, out, y)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("non-finite validation logit")
        graphs += x.size
        joint += sum(w.count("F") for w in out.executed)
        correct += int(((logits >= 0) == y.label.bool()).sum().item())
        work += sum(out.joint_witnesses)
    if graphs != len(val) or not graphs:
        raise ValueError("incomplete validation")
    return dict(val_edges=graphs * 4, val_correct=correct, val_acc=correct / (graphs * 4),
                val_calls=joint, val_joint_witnesses=work)


def run_epoch(exe, policy, opt, cfg, unit, epoch, method, slots, train, val,
              device, baseline, frozen):
    sync(device)
    start = time.perf_counter()
    exe.train(not frozen)
    if policy is not None:
        policy.train()
    torch.manual_seed(seed_for("actions", unit.key, epoch))
    rng = random.Random(seed_for("random-fit", unit.key, epoch))
    seen, calls, work, total, blocked, marginal, rounds, batches = 0, 0, 0, 0., 0, 0, 0, 0
    max_grad = 0.
    for panel, items in epoch_draws(train, cfg, unit, epoch):
        x, y = pack(items, device)
        words = interventions(method, panel, unit, items, cfg, slots, rng)
        sup = (labels_from_words([target(panel.D, item.A) for item in items], device)
               if method.endswith("_sup") else None)
        opt.zero_grad(set_to_none=True)
        out = rollout(exe, policy, x, method, panel.rounds, unit.k, words=words,
                      stochastic=method.endswith("_pg"))
        _, edge = graph_losses(exe, out, y)
        loss, baseline = objective(out, edge, sup, baseline, cfg)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], cfg["gradient_clip"],
                                               error_if_nonfinite=True, foreach=False)
        opt.step()
        max_grad = max(max_grad, float(norm))
        total += float(edge.detach().sum())
        seen += x.size
        batches += 1
        rounds += panel.rounds * x.size
        calls += sum(w.count("F") for w in out.executed)
        blocked += sum(w.count("1") for w in out.blocked)
        work += sum(out.joint_witnesses)
        marginal += x.marginal.left.numel() * panel.rounds
    if seen != sum(map(len, train.values())):
        raise AssertionError("training draws")
    sync(device)
    train_end = time.perf_counter()
    metrics = validate(exe, policy, unit, cfg, method, slots, val, device)
    sync(device)
    end = time.perf_counter()
    row = dict(epoch=epoch, train_draws=seen, batches=batches, train_edge_bce=total / seen,
               grad_norm_max=max_grad, joint_calls=calls, requests_blocked=blocked,
               joint_witnesses=work, marginal_witnesses=marginal, graph_rounds=rounds,
               train_s=train_end-start, val_s=end-train_end, epoch_s=end-start,
               baseline=baseline, **metrics)
    return row, baseline


def fit(root, cfg, unit, regime, method, slots, device, train, val):
    key = fit_key(regime, method, slots)
    path = root / "fits" / key
    done = checked(path, "done.json", required=False)
    if done:
        return done
    path.mkdir(parents=True, exist_ok=True)
    frozen = regime == "frozen"
    ref = root / "fits" / "supplied"
    parent_sha = checked(ref, "done.json")["files"]["best.pt"] if frozen else None
    identity = dict(unit=unit.key, fit=key, method=method, regime=regime, parent_sha256=parent_sha,
                    suffix=list(slots) if slots is not None else None)
    started = time.perf_counter()
    history(path / "events.jsonl", dict(event="start_or_resume", **identity))
    exe, policy = new_models(cfg, method, unit.seed, device, frozen=frozen)
    if frozen:
        exe.load_state_dict(load_state(ref / "best.pt")["executor"], strict=True)
    params = [p for model in (exe, policy) if model is not None
              for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg["lr"], foreach=False)
    last = path / "last.pt"
    rows, best, best_epoch, best_correct, baseline = [], None, 0, -1, None
    if last.exists():
        data = load_state(last)
        if data["identity"] != identity:
            raise RuntimeError(f"checkpoint identity mismatch for {key}")
        restore(exe, policy, data["weights"])
        optimizer.load_state_dict(data["optimizer"])
        rows, best = data["epochs"], data["best"]
        best_epoch, best_correct = data["best_epoch"], data["best_correct"]
        baseline = data["baseline"]
        if len(rows) > cfg["epochs"] or [r["epoch"] for r in rows] != list(range(1, len(rows)+1)):
            raise RuntimeError("invalid epoch history")
        del data
    prior_s = rows[-1].get("active_wall_s", 0.) if rows else 0.
    for epoch in range(len(rows) + 1, cfg["epochs"] + 1):
        if rows and len(rows) - best_epoch >= cfg["patience"]:
            break
        row, baseline = run_epoch(exe, policy, optimizer, cfg, unit, epoch, method, slots, train,
                                  val, device, baseline, frozen)
        if row["val_correct"] > best_correct:
            best, best_epoch, best_correct = weights(exe, policy), epoch, row["val_correct"]
        row["active_wall_s"] = prior_s + time.perf_counter() - started
        rows.append(row)
        snapshot(last, dict(weights=weights(exe, policy), optimizer=optimizer.state_dict(),
                            epochs=rows, best=best, best_epoch=best_epoch, best_correct=best_correct,
                            identity=identity, baseline=baseline))
        if epoch == 1 or epoch % 10 == 0:
            progress(f"{unit.key} {key} epoch {epoch} · valid {row['val_acc']:.4f} · best epoch {best_epoch}")
    if not rows or best is None or not math.isfinite(rows[best_epoch-1]["val_acc"]):
        raise RuntimeError("missing best checkpoint")
    if frozen:
        parent = load_state(ref / "best.pt")["executor"]
        if not all(torch.equal(best["executor"][key_], value) for key_, value in parent.items()):
            raise RuntimeError("frozen executor changed")
    csv_file(path / "epochs.csv", rows)
    snapshot(path / "best.pt", best)
    counts = dict(executor_parameters=sum(p.numel() for p in exe.parameters()),
                  router_parameters=sum(p.numel() for p in policy.parameters()) if policy else 0,
                  trainable_parameters=sum(p.numel() for p in params))
    report = publish(path, "done.json", ["epochs.csv", "best.pt"], **identity, **counts,
                     epochs=len(rows), best_epoch=best_epoch, val_correct=best_correct,
                     val_edges=rows[best_epoch-1]["val_edges"], val_acc=rows[best_epoch-1]["val_acc"],
                     selection_s=sum(r["epoch_s"] for r in rows),
                     active_wall_s=prior_s+time.perf_counter()-started,
                     train_draws=sum(r["train_draws"] for r in rows),
                     batches=sum(r["batches"] for r in rows), train_calls=sum(r["joint_calls"] for r in rows),
                     val_calls=sum(r["val_calls"] for r in rows))
    history(path / "events.jsonl", dict(event="complete", best_epoch=best_epoch))
    # Preserve a small inference checkpoint. Only remove our own superseded transient file.
    last.unlink(missing_ok=True)
    return report


def select(root, cfg, unit, records, val, device, *, screen=False):
    """Fit all candidates under equal caps, select solely on validation edge accuracy."""
    options = list(exact_slots(cfg["val_D"] - 1, unit.k))
    exe, policy = fitted(root, cfg, unit, "frozen", "oracle", None, device)
    rows, winners = [], {}
    for regime in (("frozen",) if screen else ("frozen", "refit")):
        scores = {}
        for slots in options:
            key = fit_key(regime, "selected", slots)
            if regime == "frozen":
                sync(device)
                t0 = time.perf_counter()
                m = validate(exe, policy, unit, cfg, "selected", slots, val, device)
                sync(device)
                seconds = time.perf_counter() - t0
                draws, batches, epochs = 0, 0, 0
            else:
                m = records[key]
                seconds = m["active_wall_s"]
                draws, batches, epochs = m["train_draws"], m["batches"], m["epochs"]
            scores[slots] = m["val_correct"]
            rows.append(dict(regime=regime, suffix=" ".join(map(str, slots)), fit=key,
                             val_correct=m["val_correct"], val_edges=m["val_edges"],
                             val_acc=m["val_acc"], selection_s=seconds, epochs=epochs, batches=batches,
                             train_draws=draws))
        best = min(options, key=lambda s: (-scores[s], s))
        winners[regime] = dict(suffix=list(best), fit=fit_key(regime, "selected", best),
                               val_correct=scores[best], candidates=len(options),
                               search_s=sum(r["selection_s"] for r in rows if r["regime"] == regime))
    destination = root / "screen" if screen else root
    csv_file(destination / "selection.csv", rows)
    put(destination / "selection.json", winners)
    return winners


def screen_validation(root, cfg, unit, device, val, records):
    """Optional inexpensive stage. No target population beyond validation is loaded."""
    dst = root / "screen"
    winners = select(root, cfg, unit, records, val, device, screen=True)
    rows = []
    for method in METHODS:
        slots = tuple(winners["frozen"]["suffix"]) if method == "selected" else None
        exe, policy = fitted(root, cfg, unit, "frozen", method, slots, device)
        metrics = validate(exe, policy, unit, cfg, method, slots, val, device)
        key = fit_key("frozen", method, slots)
        rows.append(dict(unit=unit.key, split="validation", method=method, fit=key,
                         best_epoch=records[key]["best_epoch"], **metrics))
        del exe, policy
    csv_file(dst / "frozen_validation.csv", rows)
    return publish(dst, "done.json", ["selection.csv", "selection.json", "frozen_validation.csv"],
                   unit=unit.key, fits=len(records), active_wall_s=sum(r["active_wall_s"] for r in records.values()),
                   fit_sha256={key: rec["files"]["best.pt"] for key, rec in records.items()})


def train_unit(root, cfg, unit, device, *, supplied_only=False, screen=False):
    complete = checked(root / "screen" if screen else root,
                       "done.json" if screen else "training.json", required=False)
    if complete:
        return complete
    tr = {D: population(unit, Panel(D), "train") for D in train_depths(unit, cfg)}
    val = population(unit, Panel(cfg["val_D"]), "val")
    records = {}
    grid = [job for job in fits(unit, cfg) if not screen or job[0] == "frozen" or job[1] == "oracle"]
    for i, (regime, method, slots) in enumerate(grid, 1):
        key = fit_key(regime, method, slots)
        progress(f"{unit.key} · fit {i}/{len(grid)} · {key}")
        try:
            records[key] = fit(root, cfg, unit, regime, method, slots, device, tr, val)
        except BaseException as exc:
            history(root / "failures.jsonl", dict(fit=key, kind=type(exc).__name__, error=str(exc)[:400]))
            raise
        if supplied_only:
            return records[key]
    if screen:
        return screen_validation(root, cfg, unit, device, val, records)
    winners = select(root, cfg, unit, records, val, device)
    table = [{k: v for k, v in r.items() if k not in {"files", "completed"}} for r in records.values()]
    csv_file(root / "fit_summary.csv", table)
    return publish(root, "training.json", ["selection.csv", "selection.json", "fit_summary.csv"] +
                   [f"fits/{key}/done.json" for key in records], winners=winners,
                   unit=unit.key, fits=len(records), total_epochs=sum(r["epochs"] for r in table),
                   train_batches=sum(r["batches"] for r in table),
                   train_draws=sum(r["train_draws"] for r in table),
                   total_fit_s=sum(r["selection_s"] for r in table),
                   total_active_wall_s=sum(r["active_wall_s"] for r in table))
