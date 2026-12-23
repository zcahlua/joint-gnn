"""E4 entry point. Read normalized JSONL locally on the server, or use smoke fixtures."""
from __future__ import annotations

import hashlib
import json
import os
import multiprocessing
import platform
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import core, e4_score
from .e4_reports import reports
from .e4_score import ALL_WORDS, SETTINGS, WORDS, parse, score, topologies


def _toy_data():
    rows = []

    def add(split, n, edges):
        arcs = [[x, y, t] for u, v, t in edges for x, y in ((u, v), (v, u))]
        rows.append(dict(split=split, n=n, edges=arcs, id=str(len(rows))))

    add('train', 3, [(0, 1, 0), (1, 2, 1)])
    add('val', 3, [(0, 2, 2), (1, 2, 1)])
    add('val', 4, [(0, 1, 1), (1, 2, 2), (2, 3, 1)])
    add('val', 4, [(0, 1, 0)])
    add('test', 3, [(0, 1, 0), (0, 2, 2)])
    add('test', 4, [(0, 1, 1), (1, 2, 2), (2, 3, 2)])
    add('test', 5, [(0, 1, 1), (1, 2, 2), (2, 3, 2), (3, 4, 1)])
    add('test', 2, [(0, 1, 1)])
    rows[-1]['edges'].pop()  # deliberate invalid row
    return b'\n'.join(json.dumps(row).encode() for row in rows)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()


def _publish_json(path, obj):
    data = _encode(obj)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def _score_batch(batch):
    return [score(r) for r in batch]


def _scores(records, cache, workers):
    """A checkpoint covers an entire immutable shard. Ignore unpublished temp files."""
    cache.mkdir(parents=True, exist_ok=True)
    eligible = [r for r in records if r.q]
    scores, pending, paths = {}, [], []
    for i in range(0, len(eligible), 64):
        batch = eligible[i:i+64]
        path = cache / f'{i:08d}.json'
        if path.is_file():
            data = json.loads(path.read_bytes())
            payload = data['payload']
            if (data['sha256'] != _sha(_encode(payload)) or payload['cache'] != cache.name
                    or [s['line'] for s in payload['rows']] != [r.line for r in batch]):
                raise ValueError(f'E4 checkpoint verification failed: {path.name}')
            scores.update((s['line'], s) for s in payload['rows'])
        else:
            pending.append(batch)
            paths.append(path)
    reused = len(scores)
    calls_now = dict(W=0, F=0)

    def collect(results):
        for path, rows in zip(paths, results):
            for action in calls_now:
                calls_now[action] += sum(s['computed_' + action] for s in rows)
            payload = dict(cache=cache.name, rows=rows)
            _publish_json(path, dict(payload=payload, sha256=_sha(_encode(payload))))
            scores.update((s['line'], s) for s in rows)
    if workers > 1 and len(pending) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            collect(pool.map(_score_batch, pending))
    else:
        collect(map(_score_batch, pending))
    core.require(len(scores) == len(eligible), 'missing E4 scores')
    return scores, reused, calls_now


def _utc():
    return datetime.now(timezone.utc).isoformat()


def run(cfg: dict, out: Path, *, smoke=False) -> dict:
    """Compute all five paper settings from the same input. No network operations."""
    workers = cfg.get('workers', 1)
    repetitions = cfg.get('bootstrap', 2000)
    seed = cfg.get('seed', 0)
    for k, v, minimum in [('workers', workers, 1), ('bootstrap', repetitions, 0), ('seed', seed, 0)]:
        if type(v) is not int or v < minimum:
            raise ValueError(f'{k} must be an integer >= {minimum}')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mode = 'smoke' if smoke else 'jsonl'
    started, clock = _utc(), time.perf_counter()
    _publish_json(out / 'E4_status.json', dict(status='running', mode=mode, started=started))
    software = dict(python=sys.version.split()[0], platform=platform.platform())
    if smoke:
        workers, repetitions = 1, min(repetitions, 8)
    else:
        if not cfg.get('data'):
            raise ValueError('E4 requires a local normalized JSONL file in cfg["data"]')
        import networkx
        import numpy
        software.update(networkx=networkx.__version__, numpy=numpy.__version__)

    phases = {}
    t, pre, cpu = _utc(), time.perf_counter(), time.process_time()
    source = _toy_data() if smoke else Path(cfg['data']).read_bytes()
    digest = _sha(source)
    records = parse(source)
    del source
    groups = topologies(records, smoke)
    phases['preprocessing'] = dict(started=t, finished=_utc(),
                                   wall_s=time.perf_counter()-pre, cpu_s=time.process_time()-cpu)

    t, wall = _utc(), time.perf_counter()
    code = {Path(f).name: _sha(Path(f).read_bytes()) for f in (core.__file__, e4_score.__file__)}
    cache_id = _sha(_encode([mode, digest, code]))
    scores, reused, calls_now = _scores(records, out / 'E4_cache' / cache_id, workers)
    phases['scoring'] = dict(started=t, finished=_utc(), wall_s=time.perf_counter()-wall)

    t, wall = _utc(), time.perf_counter()
    with tempfile.TemporaryDirectory(dir=out) as td:
        stage = Path(td)
        results = reports(stage, records, groups, scores, repetitions, seed, smoke)
        files = {}
        for path in sorted(stage.iterdir()):
            files[path.name] = _sha(path.read_bytes())
            os.replace(path, out / path.name)
    phases['summaries_and_bootstrap'] = dict(started=t, finished=_utc(), wall_s=time.perf_counter()-wall)
    summary = dict(
        mode=mode, started=started, finished=_utc(), wall_s=time.perf_counter()-clock,
        input_sha256=digest, score_code_sha256=code, checkpoint=cache_id, phases=phases,
        software=software, device='CPU', workers=workers, seed=seed, bootstrap=repetitions,
        bootstrap_status='skipped_nonpaper' if repetitions == 0 else
                         'smoke' if smoke else 'protocol' if repetitions == 2000 else 'nonpaper',
        bootstrap_rng='stdlib.Random' if smoke else 'numpy.PCG64',
        precision='integer counts, rational panel optima, float64 bootstrap',
        nondeterminism='bootstrap reductions may vary with BLAS and software versions',
        settings=[dict(D=d, b=b, words=list(WORDS[d, b])) for d, b in SETTINGS],
        rows=len(records), counts=dict(Counter(r.status for r in records)),
        invalid_reasons=dict(Counter(r.issue for r in records if r.issue)),
        unique_words=len(ALL_WORDS), cached_graphs=reused, scored_now=len(scores)-reused,
        calls_now=calls_now,
        calls_including_cached={a: sum(s['computed_' + a] for s in scores.values()) for a in 'WF'},
        artifacts_sha256=files, **results)
    _publish_json(out / 'E4_summary.json', summary)
    _publish_json(out / 'E4_status.json', dict(status='complete', mode=mode, started=started,
                                               summary_sha256=_sha(_encode(summary))))
    return summary
