"""Booktabs table fragments for verified full runs only. No manuscript edits."""
from __future__ import annotations

from .io import atomic, csv_rows

POLICIES = (
    ("weak", "Marginal only"), ("early", "Early"), ("late", "Late"), ("balanced", "Balanced"),
    ("selected", "Validation-selected"), ("random", "Random legal word"),
    ("initial_sup", "Initial, supervised"), ("initial_pg", "Initial, task only"),
    ("preview_sup", "Preview, supervised"), ("preview_pg", "Preview, task only"),
    ("online_sup", "Online, supervised"), ("online_pg", "Online, task only"),
    ("oracle", "Supplied demand"), ("joint", "All joint (uncapped)"),
)


def tabular(headers, rows, note):
    buf = [r"% " + note, r"\begingroup\scriptsize\setlength{\tabcolsep}{2.5pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r"*(len(headers)-1) + "@{}}",
           r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    for row in rows:
        if row is None:
            buf.append(r"\midrule")
        else:
            if len(row) != len(headers):
                raise ValueError("LaTeX columns")
            buf.append(" & ".join(row) + r" \\")
    return "\n".join(buf + [r"\bottomrule", r"\end{tabular*}", r"\endgroup", ""])


def metric(r, name, factor, digits):
    if int(r[name+"_n"]) != 5 or int(r["seeds"]) != 5:
        raise ValueError("A paper cell requires all five paired seeds")
    mean, sd = float(r[name])*factor, float(r[name+"_sd"])*factor
    return f"$"+format(mean, f".{digits}f")+r"\pm"+format(sd, f".{digits}f")+"$"


def table2(group, title):
    lookup = {r["method"]: r for r in group}
    if len(lookup) != len(POLICIES) or len(group) != len(lookup):
        raise ValueError("Incomplete policy grid")
    records = []
    for method, label in POLICIES:
        if method == "oracle":
            records.append(None)
        r = lookup[method]
        values = [metric(r, field, 100., 1) for field in ("accuracy", "all_correct", "coverage")]
        records.append([label, *values, metric(r, "calls", 1., 2), metric(r, "inference_ms_median", 1., 2)])
    return tabular(["Policy", r"Edge (\%)", r"All four (\%)", r"Cov. (\%)", "Calls", "Latency (ms)"],
                   records, title + ". Mean and sample SD across seeds. Latency is the per-seed median.")


def export(out, status):
    if not (status["scope"] == "paper" and status["status"] == "complete" and status["deep_checks"]):
        return []
    check_names = dict(recovery="Recovery", schedule="Terminal separation", decoder="Causal decoder")
    results = {}
    r1 = csv_rows(out / "table1.csv")
    if {r["check"] for r in r1} != set(check_names):
        raise ValueError("Incomplete E1 checks")
    data = [[check_names[r["check"]], *[str(int(r[k])) for k in
              ("graphs","comparisons","violations","unresolved")]] for r in r1]
    results["table1.tex"] = tabular(["Check", "Graphs", "Comparisons", "Violations", "Unresolved"],
                                    data, "Finite E1 verification. Comparison units differ by row.")
    all_primary = csv_rows(out / "table2.csv")
    for track,k in (("uniform",1), ("uniform",2), ("gap",2)):
        for regime in ("frozen","refit"):
            group = [r for r in all_primary if r["track"] == track and int(r["k"]) == k
                     and r["regime"] == regime and r["panel"] == status["primary"]]
            title = f"D=12, s=0, k={k}, {track}, {regime}"
            results[f"table2_{track}_k{k}_{regime}.tex"] = table2(group, title)
    primary = csv_rows(out / "table3.csv")
    if [r["split"] for r in primary] != ["val","test"]:
        raise ValueError("Incomplete E4 splits")
    data = []
    for r in primary:
        label = "Validation" if r["split"] == "val" else "Test"
        data.append([label, str(int(r["eligible"])), str(int(r["empty"])),
                     *[format(float(r[k]),".6f") for k in ("mean_graph_optimum","shared_optimum","delta")],
                     "--" if r["split"] == "val" else format(float(r["validation_word_test"]),".6f")])
    results["table3.tex"] = tabular(["Split","Eligible","Empty","Graph optimum","Shared optimum",
                                     r"$\Delta$","Val.-selected"], data,
                                     "E4 at D=6, b=1. Both optima use hindsight. Last column uses validation.")
    for name, body in results.items():
        with atomic(out / "tex" / name) as f:
            f.write(body)
    return sorted(results)
