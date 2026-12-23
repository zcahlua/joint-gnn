"""Public entry point for E1 exact verification. Python 3.10+, no dependencies."""
from contextlib import ExitStack
import json
from pathlib import Path

from .e1_recovery import recovery
from .e1_replay import Evidence, csv_writer
from .e1_schedule import schedule


def configuration(cfg, smoke):
    defaults = dict(atlas_max_n=7, prefix_max=4, recovery_max_t=5, demand_max_d=7,
                    host_max_len=10, state_limit=5000, stability_limit=256)
    minimum = dict(atlas_max_n=1, prefix_max=0, recovery_max_t=1, demand_max_d=2,
                   host_max_len=0, state_limit=1, stability_limit=1)
    caps = dict(atlas_max_n=3, prefix_max=1, recovery_max_t=2, demand_max_d=3, host_max_len=4)
    unknown = set(cfg) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown E1 keys {sorted(unknown)}")
    c = {**defaults, **cfg}
    for k, v in c.items():
        if type(v) is not int or v < minimum[k] or (k in caps and v > defaults[k]):
            raise ValueError(f"Invalid E1 {k}={v!r}")
    if smoke:
        for k, v in caps.items():
            c[k] = min(c[k], v)
        return c, "smoke"
    return c, "protocol" if all(c[k] == defaults[k] for k in caps) else "custom"


def run(cfg: dict, out: Path, *, smoke=False) -> dict:
    """Write an audit to a fresh directory. An exception never means a passed audit."""
    c, scope = configuration(cfg, smoke)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    result = dict(scope=scope, config=c, status="incomplete", table1=[])
    summary = out / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    try:
        with ExitStack() as stack:
            evidence = Evidence(stack, out)
            evidence.progress("start", scope=scope, config=c)
            row, result["recovery"] = recovery(c, smoke, out, stack, evidence)
            result["table1"].append(row)
            evidence.progress("recovery_complete", table=row)
            rows, result["schedule"] = schedule(c, out, stack, evidence)
            result["table1"].extend(rows)
            evidence.progress("schedule_complete", table=rows)
            result["replays"] = len(evidence.paths)
            result["shortest_failures"] = evidence.first
            table = csv_writer(stack, out, "table1.csv", "check graphs comparisons violations unresolved")
            for row in result["table1"]:
                table(row)
        failed = evidence.first or any(r["violations"] for r in result["table1"])
        unresolved = any(r["unresolved"] for r in result["table1"])
        result["status"] = "failed" if failed else "unresolved" if unresolved else "passed"
    except Exception as exc:
        result["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        with summary.open("x", encoding="utf-8") as fp:
            json.dump(result, fp, ensure_ascii=False, indent=2, allow_nan=False)
            fp.write("\n")
    if result["status"] != "passed":
        raise RuntimeError(f"E1 {result['status']} — see {summary}")
    return result
