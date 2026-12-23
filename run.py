#!/usr/bin/env python3
"""JointGNN command line. No network use except explicit prepare-zinc --download."""
from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from jointgnn.io import (ROOT, config, encode, get, identify, progress, read_manifest, run_directory,
                         run_session)
from jointgnn.plans import design_rows
from jointgnn.report import collect, summarize
from jointgnn.stages import (chosen_units, field_stage, neural_stage, setup_device, symbolic_stage)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="check extracted source manifest")
    ret = sub.add_parser("verify-results", help="check a results ZIP and show scope and missing jobs")
    ret.add_argument("archive", type=Path)
    sub.add_parser("selftest", help="tiny standard-library fixtures only")
    check = sub.add_parser("server-check", help="CPU integration, CUDA and gradient checks with synthetic data")
    check.add_argument("--memory-probe", action="store_true", help="include full-width synthetic shape checks")
    plan = sub.add_parser("plan", help="show design counts with no training, data or GPU")
    plan.add_argument("--json", action="store_true")
    plan.add_argument("--config", type=Path)
    zinc = sub.add_parser("prepare-zinc", help="export an existing PyG ZINC subset cache to JSONL")
    zinc.add_argument("--pyg-root", type=Path, default=ROOT / "data/pyg_zinc")
    zinc.add_argument("--data", type=Path, default=ROOT / "data/zinc.jsonl")
    zinc.add_argument("--download", action="store_true", help="allow PyG to download into an empty directory")
    for name, desc in (
        ("symbolic-smoke", "reduced E1 and toy E4 with the standard library"),
        ("smoke", "run server checks and a short, isolated E1 through E4 exercise"),
        ("e1", "exact recovery, schedules and causal decoder"),
        ("e4", "exact ZINC structural diagnostic, all panels"),
        ("neural", "E2 and E3, one or all units"),
        ("synthetic", "E1, E2 and E3 without ZINC"),
        ("all", "complete E1 through E4 on prepared ZINC"),
        ("status", "read-only progress, usable while a run is active"),
        ("report", "rebuild the verified aggregate from completed panels"),
        ("collect", "create a local ZIP of available results and audit evidence")):
        p = sub.add_parser(name, help=desc)
        p.add_argument("--out", type=Path, default=ROOT / "results", help="parent of paper and smoke directories")
        if name not in ("smoke", "symbolic-smoke"):
            p.add_argument("--config", type=Path, help="complete custom protocol JSON")
        if name in ("e4", "all"):
            p.add_argument("--data", type=Path, default=ROOT / "data/zinc.jsonl")
            p.add_argument("--workers", type=int, default=1, help="CPU E4 worker count only")
        if name in ("status", "report", "collect"):
            p.add_argument("--smoke", action="store_true", help="operate on the smoke output tree")
        if name in ("neural", "all", "synthetic"):
            p.add_argument("--all-timings", action="store_true", help="also time every transfer panel")
        if name == "neural":
            p.add_argument("--track", choices=("uniform", "gap"))
            p.add_argument("--k", type=int, choices=(1, 2))
            p.add_argument("--seed", type=int)
            p.add_argument("--phase", choices=("supplied", "screen", "train", "eval", "timing", "all"), default="all")
        if name == "report":
            p.add_argument("--strict", action="store_true", help="nonzero exit if incomplete or under review")
        if name == "collect":
            p.add_argument("--checkpoints", action="store_true", help="include local .pt files as well")
    cli.set_defaults(phase="all", all_timings=False, track=None, k=None, seed=None, data=None,
                     workers=1, config=None, smoke=False)
    return cli


def test(*patterns):
    suite = unittest.TestSuite()
    for pattern in patterns:
        suite.addTests(unittest.TestLoader().discover(str(ROOT / "tests"), pattern=pattern,
                                                      top_level_dir=str(ROOT)))
    if not suite.countTestCases() or not unittest.TextTestRunner(verbosity=2, buffer=True).run(suite).wasSuccessful():
        raise RuntimeError("self checks failed")


def server_checks(probe=False):
    device, env = setup_device()
    progress(f"Server environment · {encode(env)}")
    test("test_*.py", "server_checks.py", "gpu_checks.py")
    if probe:
        from tests.gpu_checks import memory_probe
        memory_probe(device)


def plan(cfg, tag, machine):
    rows = list(design_rows(cfg["neural"]))
    totals = dict(scope=tag, units=len(rows), fits=sum(r["fits"] for r in rows),
                  validation_refits=sum(r["refit_candidates"] for r in rows),
                  max_train_minibatches=sum(r["fits"] * r["epochs_max"] * r["batches_per_epoch"]
                                            for r in rows))
    if machine:
        print(encode(dict(totals=totals, units=rows)))
    else:
        print("Unit            train    val   test    fits   refit search    panels")
        for r in rows:
            print(f"{r['unit']:<15} {r['train_graphs']:>5} {r['val_graphs']:>6} {r['test_graphs']:>6}"
                  f" {r['fits']:>7} {r['refit_candidates']:>14} {r['test_panels']:>9}")
        print(encode(totals))
        print("Counts are planned maxima. Training may stop early. No data or models were loaded.")


def status(parent, identity):
    if not (parent / "protocol.json").exists():
        print("No run started at", parent)
        return
    if get(parent / "protocol.json") != identity:
        raise RuntimeError("Protocol mismatch")
    cfg = identity["config"]["neural"]
    print("Run", parent, flush=True)
    for stage in ("e1", "e4"):
        print(stage.upper(), "finished" if (parent / stage / "done.json").exists() else "pending")
    for row in design_rows(cfg):
        if identity["scope"] == "smoke" and row["unit"] != "uniform-k2-s0":
            continue
        u = parent / "units" / row["unit"]
        n = len(list((u / "fits").glob("*/done.json")))
        p = len(list((u / "evaluation").glob("*/done.json")))
        t = len(list((u / "timing").glob("*/done.json")))
        print(f"{row['unit']:<15} fits {n:>2}/{row['fits']}  panels {p}/{row['test_panels']}  timed {t}")
    print("Progress counts only. Use report --strict for an integrity check.")


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10+ is required")
    args = parser().parse_args()
    action = args.command
    if action == "verify":
        print("Verified", read_manifest(), "source files.")
        return 0
    if action == "verify-results":
        from jointgnn.archive import verify_results
        print(encode(verify_results(args.archive)))
        return 0
    if action == "selftest":
        test("test_*.py")
        return 0
    if action == "server-check":
        server_checks(args.memory_probe)
        return 0
    if action == "prepare-zinc":
        from jointgnn.zinc import prepare
        info = prepare(args.pyg_root, args.data, download=args.download)
        print(encode(info))
        return 0
    smoke = args.smoke or action in ("smoke", "symbolic-smoke")
    cfg, tag = config(args.config, smoke=smoke)
    if action == "plan":
        plan(cfg, tag, args.json)
        return 0
    identity = identify(cfg, tag)
    parent = run_directory(args.out, identity)
    if action == "status":
        status(parent, identity)
        return 0
    if action in ("report", "collect") and not (parent / "protocol.json").is_file():
        raise FileNotFoundError(f"No prior run at {parent}")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if action in ("all", "e4") and not (parent / "e4/done.json").exists() and not args.data.is_file():
        raise FileNotFoundError("ZINC JSONL missing. Use prepare-zinc, --data, or run synthetic first.")
    if action == "neural":
        chosen_units(cfg["neural"], False, args)
    progress(f"{action} · {tag} · {parent}")
    with run_session(parent, identity, action):
        if action == "report":
            result = summarize(parent, identity)
            return int(args.strict and result["status"] != "complete") * 2
        if action == "collect":
            collect(parent, identity, checkpoints=args.checkpoints)
            return 0
        if action == "smoke":
            server_checks()
        if action in ("smoke", "symbolic-smoke", "e1", "synthetic", "all"):
            symbolic_stage(parent, cfg, smoke)
        if action in ("smoke", "symbolic-smoke", "e4", "all"):
            field_stage(parent, cfg, smoke, args.data, args.workers)
        if action in ("smoke", "neural", "synthetic", "all"):
            neural_stage(parent, cfg, smoke, args)
        if action in ("smoke", "all", "synthetic"):
            result = summarize(parent, identity)
            if action != "synthetic" and result["status"] != "complete":
                raise RuntimeError("Run requires review. See report/status.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
