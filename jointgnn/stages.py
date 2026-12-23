"""CPU experiment stages and single-device neural prerequisites."""
from __future__ import annotations

import math
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path

from .io import (checked, csv_file, csv_rows, get, progress, publish, put, sha)
from .plans import Unit, units


def peak_rss():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n if sys.platform == "darwin" else 1024*n


def symbolic_stage(parent, cfg, smoke):
    from . import e1
    out = parent / "e1"
    if checked(out, "done.json", required=False):
        progress("E1 already complete and verified")
        return
    if out.exists():
        raise FileExistsError(f"Unverified E1 directory {out}")
    attempts = parent / "e1_attempts"
    attempts.mkdir(exist_ok=True)
    work = attempts / f"attempt-{len(list(attempts.iterdir()))+1:03d}"
    start = time.perf_counter()
    progress(f"E1 exact check · follow {work}/progress.jsonl")
    result = e1.run(cfg["e1"], work, smoke=smoke)
    if result["status"] != "passed":
        raise RuntimeError(f"E1 requires review at {work}")
    names = [f.relative_to(work).as_posix() for f in sorted(work.rglob("*")) if f.is_file()]
    publish(work, "done.json", names, scope=result["scope"], wall_s=time.perf_counter()-start,
            process_peak_rss_bytes=peak_rss(), status=result["status"])
    work.rename(out)
    progress(f"E1 completed · {out / 'table1.csv'}")


def time_cpu_panel(out, input_bytes, *, smoke):
    from .e4_score import parse, parse_row, score
    raw = input_bytes.splitlines()
    eligible = [r for r in parse(input_bytes) if r.split == "test" and r.q]
    if not eligible:
        return {"status": "no_eligible_test_records"}
    random.Random(0).shuffle(eligible)
    rows = []
    warmup, repeats = (1, 2) if smoke else (20, 100)
    for r in range(-warmup, repeats):
        row = eligible[r % len(eligible)]
        t0 = time.perf_counter_ns()
        parsed = parse_row(row.line, raw[row.line-1])
        t1 = time.perf_counter_ns()
        rec = score(parsed)
        t2 = time.perf_counter_ns()
        if r >= 0:
            rows.append(dict(rep=r, line=row.line, n=row.n, q=row.q,
                             parse_ms=(t1-t0)/1e6, all_words_and_closure_ms=(t2-t1)/1e6,
                             W=rec["computed_W"], F=rec["computed_F"], support=rec["support"]))
    csv_file(out / "cpu_timing.csv", rows)
    vals = sorted(r["all_words_and_closure_ms"] for r in rows)

    def pct(p):
        i = p * (len(vals)-1)
        a, b = math.floor(i), math.ceil(i)
        return vals[a] + (i-a)*(vals[b]-vals[a])
    return dict(status="complete", warmups=warmup, repeats=repeats, median_ms=pct(.5), p95_ms=pct(.95),
                measured="batch-one CPU full structural sweep and beta closure")


def e4_validity(source, out, s, smoke):
    """Raw E4 may complete on malformed data. Publication checks are stricter."""
    issues = []
    if not smoke:
        if not source["official_sizes"]:
            issues.append("ZINC split sizes differ from 10000 / 1000 / 1000")
        if source["invalid"]:
            issues.append("invalid ZINC records, see E4_graphs.jsonl")
        if source["source"] != "pyg_zinc_subset":
            issues.append("independently supplied JSONL, verify source")
        if s["bootstrap_status"] != "protocol":
            issues.append("nonstandard bootstrap count")
    rows = csv_rows(out / "E4_panels.csv")
    if len(rows) != 25 or any(int(row["eligible"]) < 1 for row in rows):
        issues.append("empty or missing E4 panels")
    for row in rows:
        if row["split"] == "test" and (not row["validation_word"] or not row["validation_word_test"]):
            issues.append("no validation selection or held-out score")
            break
    return issues


def field_stage(parent, cfg, smoke, data, workers):
    from . import e4
    from .zinc import audit_input
    out = parent / "e4"
    out.mkdir(exist_ok=True)
    existed = checked(out, "done.json", required=False)
    if existed and (smoke or not Path(data).is_file()):
        progress("E4 already complete and verified")
        return
    source = {"source": "toy"} if smoke else audit_input(data)
    stamp = out / "input.json"
    if stamp.exists() and get(stamp) != source:
        raise ValueError("E4 input changed. Use the original file or a new --out.")
    if existed:
        progress("E4 already complete and verified")
        return
    put(stamp, source)
    progress(f"E4 · {source['source']} · {workers if not smoke else 1} CPU worker(s)")
    result = e4.run(dict(cfg["e4"], data=str(data), workers=workers), out, smoke=smoke)
    if not smoke and result["input_sha256"] != source["sha256"]:
        raise ValueError("E4 input changed during execution")
    if get(out / "E4_status.json")["summary_sha256"] != sha(out / "E4_summary.json"):
        raise ValueError("E4 summary file mismatch")
    files = result["artifacts_sha256"]
    if any(sha(out / name) != value for name, value in files.items()):
        raise ValueError("E4 artifact mismatch")
    raw = e4._toy_data() if smoke else Path(data).read_bytes()
    bench = time_cpu_panel(out, raw, smoke=smoke)
    issues = e4_validity(source, out, result, smoke)
    names = list(files) + ["E4_summary.json", "E4_status.json", "input.json"]
    if bench["status"] == "complete":
        names.append("cpu_timing.csv")
    publish(out, "done.json", names, review=issues, timing=bench, process_peak_rss_bytes=peak_rss(),
            rows=result["rows"], input_sha256=result["input_sha256"])
    progress(f"E4 completed · {out / 'E4_table3.csv'} · review flags {len(issues)}")


def chosen_units(cfg, smoke, args):
    if smoke:
        return [Unit("uniform", 2, 0)]
    res = [u for u in units(cfg) if (args.track is None or args.track == u.track) and
           (args.k is None or args.k == u.k) and (args.seed is None or args.seed == u.seed)]
    if not res:
        raise ValueError("No such run. Gap transfer uses k=2. Check seed and protocol.")
    return res


def setup_device():
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visibility is not None and (not visibility.strip() or "," in visibility):
        raise RuntimeError("Select exactly one visible GPU using CUDA_VISIBLE_DEVICES.")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required. No CPU/MPS fallback.")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    env = dict(python=platform.python_version(), platform=platform.system(),
               cuda_runtime=str(torch.version.cuda), cudnn=torch.backends.cudnn.version(),
               torch=str(torch.__version__), device=torch.cuda.get_device_name(device),
               compute_capability=list(torch.cuda.get_device_capability(device)),
               device_bytes=props.total_memory, memory_precision="float32", tf32=False,
               deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
               cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"], cpu_threads=torch.get_num_threads())
    return device, env


def neural_stage(parent, cfg, smoke, args):
    device, env = setup_device()
    from .train import train_unit
    from .evaluate import evaluate_unit
    from .timing import time_unit
    stamp = parent / "device.json"
    if stamp.exists() and get(stamp) != env:
        raise RuntimeError("GPU or environment differs from recorded run. Use the same device class and software.")
    put(stamp, env)
    progress(f"Single GPU · {env['device']} · torch {env['torch']} · float32")
    jobs = chosen_units(cfg["neural"], smoke, args)
    phase = args.phase if args.command == "neural" else "all"
    for unit in jobs:
        root = parent / "units" / unit.key
        root.mkdir(parents=True, exist_ok=True)
        if phase in ("all", "train", "supplied", "screen"):
            train_unit(root, cfg["neural"], unit, device, supplied_only=phase == "supplied",
                       screen=phase == "screen")
        if phase in ("all", "eval"):
            evaluate_unit(root, cfg["neural"], unit, device)
        if phase in ("all", "timing"):
            time_unit(root, cfg["neural"], unit, device, extended=args.all_timings)
