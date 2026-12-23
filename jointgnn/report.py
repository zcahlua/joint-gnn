"""Aggregate within a locked protocol. Missing jobs and failed audits remain visible."""
from __future__ import annotations

import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from statistics import fmean, stdev

from .audit import verify_selection, verify_timing, verify_traces
from .io import atomic, checked, csv_file, csv_rows, get, progress, put, sha, utc
from .plans import (METHODS, REGIMES, Panel, Unit, demands, design_rows,
                    legal_words, panels, units)

METRICS = ("accuracy", "all_correct", "coverage", "nominal_coverage", "accuracy_given_coverage",
           "calls", "rejected", "rejected_rate", "violation_rate", "over_reference_cap",
           "teacher_action_accuracy", "teacher_masked_accuracy", "teacher_slot_exact",
           "route_target_agreement", "decision_ms_per_graph", "inference_ms_median",
           "inference_ms_p95", "combined_ms_median", "preprocess_ms_median", "mean_linear_macs",
           "peak_allocated_bytes")
GROUP = ("track", "k", "panel", "regime")
EXPECTED = {(r, m) for r in REGIMES for m in METHODS}


def avg_sd(rows, keys, names, expected):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[col] for col in keys)].append(row)
    results = []
    for key, items in sorted(grouped.items()):
        out = dict(zip(keys, key))
        seeds = sorted(int(r["seed"]) for r in items)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate seed in {key}")
        out.update(seeds=len(items), expected_seeds=expected, present=" ".join(map(str, seeds)))
        for name in names:
            vals = [float(r[name]) for r in items if r.get(name) not in (None, "")]
            out[name] = fmean(vals) if vals else None
            out[name+"_sd"] = stdev(vals) if len(vals) > 1 else None
            out[name+"_n"] = len(vals)
        results.append(out)
    return results


def paired(rows):
    """Same seed, stratum, graph, loss and regime. Return all paired graph/seed contrasts."""
    data = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in GROUP + ("unit", "seed"))
        ix = (row["method"], row["sample"])
        if ix in data[key]:
            raise ValueError("duplicate graph result")
        data[key][ix] = float(row["accuracy"])
    by_graph, by_seed = [], []
    for key, scores in data.items():
        samples = sorted({sample for _, sample in scores})
        if len(scores) != len(samples)*len(METHODS):
            raise ValueError("non-paired test populations")
        for loss in ("sup", "pg"):
            lhs = "online_" + loss
            for rhs in ("selected", "preview_" + loss):
                base = dict(zip(GROUP + ("unit", "seed"), key))
                base.update(from_method=lhs, subtract=rhs)
                delta = [scores[lhs, sample]-scores[rhs, sample] for sample in samples]
                for sample, diff in zip(samples, delta):
                    by_graph.append(dict(**base, sample=sample, delta=diff))
                by_seed.append(dict(**base, graphs=len(samples), delta=fmean(delta)))
    return by_graph, by_seed


def verify_evaluation(folder, unit, panel, cfg):
    rows = csv_rows(folder / "summary.csv")
    graph_rows = csv_rows(folder / "graphs.csv")
    if (len(rows) != len(EXPECTED) or {(r["regime"], r["method"]) for r in rows} != EXPECTED
            or any(r["unit"] != unit.key or r["panel"] != panel.key for r in rows)):
        raise ValueError(f"Wrong test grid for {unit.key} {panel.key}")
    n = len(demands(unit, panel.D, "test"))
    if len(graph_rows) != n*len(EXPECTED) or any(int(r["graphs"]) != n for r in rows):
        raise ValueError(f"Wrong denominators for {unit.key} {panel.key}")
    for r in rows:
        random_exact = (r["regime"] == "frozen" and r["method"] == "random"
                        and panel.variant == "base" and panel.D == cfg["val_D"]+1)
        factor = len(legal_words(panel.rounds, unit.k, exact=True)) if random_exact else 1
        if int(r["executions"]) != n*factor:
            raise ValueError("incomplete random schedule comparison")
        if r["method"] != "joint" and float(r["violation_rate"]) != 0.:
            raise ValueError("budget violation in matched arm")
        if (float(r["coverage"]) == 0.) != (r["accuracy_given_coverage"] == ""):
            raise ValueError("conditional accuracy not handled consistently")
    return rows, graph_rows


def summarize(parent, identity, *, deep=True):
    # Invalidate stale success markers before rebuilding, even after an interrupted check.
    stamp = parent / "report/status.json"
    info = dict(scope=identity["scope"], run_id=identity["run_id"], deep_checks=deep, started=utc())
    put(stamp, dict(info, status="checking"))
    try:
        return _build_report(parent, identity, deep=deep)
    except BaseException as exc:
        put(stamp, dict(info, status="audit_failed", error=str(exc)[:500]))
        raise


def _build_report(parent, identity, *, deep):
    cfg = identity["config"]["neural"]
    smoke = identity["scope"] == "smoke"
    jobs = [Unit("uniform", 2, 0)] if smoke else units(cfg)
    expected_seeds = 1 if smoke else len(cfg["seeds"])
    primary = Panel(cfg["val_D"]+1).key
    out = parent / "report"
    out.mkdir(exist_ok=True)
    missing, review, per_unit = [], [], []
    cpu = {}
    for stage, table in (("e1", "table1.csv"), ("e4", "E4_table3.csv")):
        folder = parent / stage
        audit = checked(folder, "done.json", required=False, subset=None if deep else [table])
        if not audit:
            missing.append(stage)
            continue
        cpu[stage] = audit
        if stage == "e1":
            if (audit["status"] != "passed" or
                    any(int(r["violations"]) or int(r["unresolved"]) for r in csv_rows(folder / table))):
                review.append("E1 violations or unresolved cases")
        else:
            review.extend(audit["review"])
        csv_file(out / ("table1.csv" if stage == "e1" else "table3.csv"), csv_rows(folder / table))
    seed_rows, primary_rows, contrast, all_contrast, hindsight, bounds, costs, times = [], [], [], [], [], [], [], []
    matrix = {(r["unit"]): r for r in design_rows(cfg)}
    for unit in jobs:
        root = parent / "units" / unit.key
        train = checked(root, "training.json", required=False) if root.exists() else None
        expected = matrix[unit.key]
        finished = len(list((root / "fits").glob("*/done.json")))
        unit_row = dict(unit=unit.key, fits_done=finished, expected_fits=expected["fits"],
                        training_committed=int(bool(train)), panels_done=0, expected_panels=len(panels(cfg)),
                        primary_timing=0)
        per_unit.append(unit_row)
        if not train:
            missing.append(unit.key + "/train")
        else:
            if finished != expected["fits"] or train["fits"] != finished:
                raise ValueError(f"wrong number of fits for {unit.key}")
            if deep:
                verify_selection(root, cfg, unit)
                for stamp in sorted((root / "fits").glob("*/done.json")):
                    checked(stamp.parent, stamp.name)
            costs.append(dict(unit=unit.key, fits=finished, total_epochs=train["total_epochs"],
                              train_batches=train["train_batches"], train_draws=train["train_draws"],
                              total_fit_s=train["total_fit_s"], active_wall_s=train["total_active_wall_s"],
                              frozen_candidates=train["winners"]["frozen"]["candidates"],
                              frozen_search_s=train["winners"]["frozen"]["search_s"],
                              refit_candidates=train["winners"]["refit"]["candidates"],
                              refit_search_s=train["winners"]["refit"]["search_s"]))
        done = checked(root, "evaluation.json", required=False)
        if not done:
            missing.append(unit.key + "/eval")
        for panel in panels(cfg):
            tf = root / "timing" / panel.key
            timing = checked(tf, "done.json", required=False)
            table = {}
            if timing:
                panel_times = csv_rows(tf / "summary.csv")
                table = {(r["regime"], r["method"]): r for r in panel_times}
                if len(panel_times) != len(EXPECTED) or set(table) != EXPECTED or any(int(r["repeats"]) != cfg["timing_repeats"]
                       or int(r["warmups"]) != cfg["timing_warmup"] for r in panel_times):
                    raise ValueError("incorrect timing protocol")
                if deep:
                    verify_timing(tf, unit, panel, cfg, table)
                times.extend(panel_times)
            if panel.key == primary:
                unit_row["primary_timing"] = int(bool(timing))
                if not timing:
                    missing.append(unit.key + "/timing")
            folder = root / "evaluation" / panel.key
            doc = checked(folder, "done.json", required=False, subset=None if deep else ["graphs.csv", "summary.csv"])
            if not doc:
                if done:
                    raise ValueError(f"missing committed panel {panel.key}")
                continue
            unit_row["panels_done"] += 1
            if doc["alerts"]:
                review.append(f"{unit.key} {panel.key}: {doc['alerts']} numerical/equivariance alerts")
            rows, g = verify_evaluation(folder, unit, panel, cfg)
            if deep:
                verify_traces(root, folder, cfg, unit, panel, rows, g)
            pair_rows, pair_means = paired(g)
            all_contrast.extend(pair_rows)
            contrast.extend(pair_means)
            for r in rows:
                t = table.get((r["regime"], r["method"]), {})
                for name in METRICS:
                    if name in t:
                        r[name] = t[name]
                seed_rows.append(r)
                if panel.key == primary:
                    primary_rows.append(r)
            if (folder / "hindsight.json").exists():
                h = get(folder / "hindsight.json")
                if h["candidates"] != len(legal_words(panel.rounds, unit.k)):
                    raise ValueError("incomplete hindsight reference")
                hindsight.append(h)
            if (folder / "theory.json").exists():
                bounds.append(get(folder / "theory.json"))
    seed_summary = avg_sd(seed_rows, GROUP + ("method",), METRICS, expected_seeds)
    delta_summary = avg_sd(contrast, GROUP + ("from_method", "subtract"), ("delta",), expected_seeds)
    outputs = {
        "progress.csv": per_unit, "selection_cost.csv": costs,
        "all_seed_metrics.csv": seed_rows, "all_panels.csv": seed_summary,
        "table2_by_seed.csv": primary_rows,
        "table2.csv": [r for r in seed_summary if r["panel"] == primary],
        "timing.csv": times, "paired_by_graph.csv": all_contrast, "paired_by_seed.csv": contrast,
        "paired_summary.csv": delta_summary, "hindsight_only.csv": hindsight, "theory_only.csv": bounds,
    }
    for name, rows in outputs.items():
        csv_file(out / name, rows)
    status = "incomplete" if missing else "review" if review else "complete"
    result = dict(status=status, scope=identity["scope"], run_id=identity["run_id"], missing=missing,
                  review=review, expected_units=len(jobs), fits=sum(r["fits_done"] for r in per_unit),
                  expected_fits=sum(r["expected_fits"] for r in per_unit), generated=utc(),
                  deep_checks=deep, primary=primary)
    from .latex_tables import export
    result["table_fragments"] = export(out, result)
    put(out / "status.json", result)
    with atomic(out / "REPORT.md") as f:
        f.write(f"# JointGNN · {result['scope']} · {status}\n\n")
        f.write(f"Completed fits {result['fits']} / {result['expected_fits']}. ")
        f.write(f"Primary panel {primary}. Missing stages {len(missing)}. Review items {len(review)}.\n\n")
        if identity["scope"] != "paper":
            f.write("This is a diagnostic run. Keep it separate from the paper tables.\n\n")
        if missing or review:
            f.write("Interpret any tables as provisional. See status.json for unresolved items.\n\n")
            f.write("".join(f"- {x}\n" for x in missing + review) + "\n")
        f.write("Metrics are fractions. Each graph has equal weight. Seeds are paired within a stratum. "
                "SD uses the sample convention. A blank conditional accuracy has zero covered mass. "
                "The joint endpoint is uncapped. Supplied words are privileged controls. "
                "Hindsight scores and exact information ceilings have separate files.\n")
    progress(f"Report · {result['scope']} · {status} · {result['fits']}/{result['expected_fits']} fits "
             f"· {len(missing)} missing · {len(review)} warnings")
    return result


def collect(parent, identity, *, checkpoints=False):
    status = summarize(parent, identity)
    mark = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = parent.parent / f"JointGNN-{parent.name}-{status['status']}-{mark}.zip"
    manifest = []
    with atomic(target, binary=True) as f, zipfile.ZipFile(f, mode="w", compression=zipfile.ZIP_DEFLATED,
                                                          compresslevel=5, allowZip64=True) as z:
        for item in sorted(parent.rglob("*")):
            rel = item.relative_to(parent)
            if (rel.parts[0] not in {"e1", "e4", "units", "report", "symbolic", "e1_attempts",
                                     "events.jsonl", "protocol.json", "device.json"}
                    or not item.is_file() or item.is_symlink() or item.name.startswith(".")
                    or any(k in rel.parts for k in ("E4_cache", "__pycache__"))
                    or item.suffix not in (".json", ".jsonl", ".csv", ".gz", ".md", ".tex", ".pt")
                    or (item.suffix == ".pt" and not checkpoints)):
                continue
            path = rel.as_posix()
            z.write(item, path)
            manifest.append(f"{sha(item)}  {path}\n")
        z.writestr("SHA256SUMS", "".join(manifest))
    with zipfile.ZipFile(target) as pack:
        if pack.testzip() is not None:
            raise RuntimeError("invalid collection archive")
    with atomic(target.with_suffix(".zip.sha256")) as f:
        f.write(sha(target) + "  " + target.name + "\n")
    progress(f"Local evidence archive · {target}")
    return target
