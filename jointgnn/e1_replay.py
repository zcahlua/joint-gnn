"""Replay from adjacency, independent of core.Pairs and its interning order."""
import csv
import gzip
import io
import json
from time import monotonic
from contextlib import contextmanager

from .core import edges


def write_line(file, row):
    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


@contextmanager
def compressed(path):
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                              mtime=0, compresslevel=3) as stream:
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
            yield text


def csv_writer(stack, out, name, fields):
    fp = stack.enter_context((out / name).open("x", encoding="utf-8", newline=""))
    writer = csv.DictWriter(fp, fieldnames=fields.split())
    writer.writeheader()
    return writer.writerow


class Replay:
    """Expand exact records as a lossless per-round DAG, including zero/empty channels."""
    def __init__(self, gs):
        self.pairs, self.index, self.groups, self.rev = [], [], [], []
        d = []
        for i, g in enumerate(gs):
            ids = {}
            for x, left in enumerate(g):
                for y, right in enumerate(g):
                    h = 0 if x == y else 1 if y in left else 2 if left & right else None
                    if h is not None:
                        ids[x, y] = len(d)
                        self.pairs.append((i, x, y))
                        d.append(h)
            self.index.append(ids)
            for x, y in ids:
                self.rev.append(ids[y, x])
                cells = [[] for _ in range(9)]
                for w in range(len(g)):
                    if (x, w) in ids and (w, y) in ids:
                        u, v = ids[x, w], ids[w, y]
                        cells[3 * d[u] + d[v]].append((u, v))
                self.groups.append(tuple((r, tuple(cell)) for r, cell in enumerate(cells)))
        self.dim = tuple(d)
        self.data = dict(graphs=[dict(n=len(g), edges=edges(g)) for g in gs],
                         pairs=self.pairs, reverse=self.rev, distances=d, channels=self.groups,
                         levels={})
        self.levels = {"": self.dim}

    def expand(self, word):
        for t, a in enumerate(word, 1):
            key = word[:t]
            if key in self.levels:
                continue
            prev = self.levels[key[:-1]]
            records = []
            for k, cells in enumerate(self.groups):
                channels = []
                for r, cell in cells:
                    rows = tuple((prev[u], prev[v]) for u, v in cell)
                    if a == "W":
                        obs = (tuple(sorted(x for x, _ in rows)), tuple(sorted(y for _, y in rows)))
                    else:
                        obs = tuple(sorted(rows))
                    channels.append((r, obs))
                records.append((prev[k], tuple(channels)))
            nodes = sorted(set(records))
            names = {row: i for i, row in enumerate(nodes)}
            colour = tuple(names[row] for row in records)
            self.levels[key] = colour
            self.data["levels"][key] = dict(previous=key[:-1], nodes=nodes, ids=colour)
        return self.levels[word]

    def oriented(self, word, roots):
        c = self.expand(word)
        return [(c[i], c[self.rev[i]]) for i in roots]


class Evidence:
    def __init__(self, stack, out):
        self.out = out
        self.started = monotonic()
        self.events = stack.enter_context((out / "progress.jsonl").open("x", encoding="utf-8"))
        self.failures = stack.enter_context((out / "failures.jsonl").open("x", encoding="utf-8"))
        self.diagnostics = stack.enter_context((out / "diagnostics.jsonl").open("x", encoding="utf-8"))
        self.paths = {}
        self.recent = {}
        self.first = {}

    def progress(self, stage, **record):
        write_line(self.events, dict(stage=stage, elapsed_s=round(monotonic() - self.started, 3),
                                     **record))
        self.events.flush()
        self.diagnostics.flush()

    def get(self, key, graphs, words):
        """Cache a few expanded DAGs. Identical witnesses share the file on disk."""
        record = (key, tuple(words))
        if record in self.recent:
            return self.recent[record], self.paths[record]
        replay = Replay(graphs)
        for word in words:
            replay.expand(word)
        if record not in self.paths:
            rel = f"replays/{len(self.paths):06d}.json.gz"
            (self.out / "replays").mkdir(exist_ok=True)
            with compressed(self.out / rel) as fp:
                write_line(fp, replay.data)
            self.paths[record] = rel
        if len(self.recent) >= 4:
            self.recent.pop(next(iter(self.recent)))
        self.recent[record] = replay
        return replay, self.paths[record]

    def log(self, row, *, failure):
        fp = self.failures if failure else self.diagnostics
        write_line(fp, row)
        if failure:
            fp.flush()
            key = row["check"]
            length = len(row.get("word", ""))
            if key not in self.first or length < len(self.first[key].get("word", "")):
                self.first[key] = row
