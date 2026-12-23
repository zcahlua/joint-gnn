"""E4. Exact graph-weighted panel means and descriptive cluster resampling."""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from math import floor

from .e4_score import SETTINGS, SPLITS, WORDS


def _mean(values):
    values = list(values)
    return sum(values, Fraction()) / len(values) if values else None


def _number(name, value):
    return {name: float(value) if value is not None else None,
            name + '_exact': str(value) if value is not None else None}


def _csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panel(eligible, scores, setting, selection=None):
    """Both hindsight optima use the same eligible graphs. Resolve ties exactly."""
    words = WORDS[setting]
    best = {r.line: max(scores[r.line]['separated'][w] for w in words) for r in eligible}
    means = {w: _mean(Fraction(scores[r.line]['separated'][w], r.q) for r in eligible)
             for w in words}
    graph_opt = _mean(Fraction(best[r.line], r.q) for r in eligible)
    shared = max(means.values()) if eligible else None
    ties = [w for w in words if eligible and means[w] == shared]
    delta = graph_opt - shared if eligible else None
    summary = dict(n_words=len(words), **_number('mean_graph_optimum', graph_opt),
                   **_number('shared_optimum', shared), **_number('delta', delta),
                   hindsight_word=ties[0] if ties else None, n_optimal_words=len(ties),
                   validation_word=selection,
                   **_number('validation_word_test', means.get(selection)))
    per_word = [dict(word=w, **_number('mean', means[w]), hindsight_optimal=int(w in ties),
                     optimal_graphs=sum(scores[r.line]['separated'][w] == best[r.line]
                                        for r in eligible)) for w in words]
    return summary, per_word


def _group_matrix(eligible, groups, scores):
    # Group sums, not group means. Column zero holds numbers of graphs.
    # For each setting: sum of per-graph optima, then sum of regrets for each word.
    size = 1 + sum(1 + len(ws) for ws in WORDS.values())
    matrix = defaultdict(lambda: [0.0] * size)
    for r in eligible:
        vec = matrix[groups[r.line]]
        vec[0] += 1
        i = 1
        for setting in SETTINGS:
            hit = [scores[r.line]['separated'][w] for w in WORDS[setting]]
            peak = max(hit)
            vec[i] += peak / r.q
            i += 1
            for x in hit:
                vec[i] += (peak - x) / r.q
                i += 1
    return [matrix[k] for k in sorted(matrix)]


def _resample(matrix, repetitions, seed, smoke):
    n = len(matrix)
    if smoke:
        rng = random.Random(seed)
        for _ in range(repetitions):
            yield [sum(col) for col in zip(*rng.choices(matrix, k=n))]
        return
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    base = np.asarray(matrix, dtype=np.float64)
    for start in range(0, repetitions, 64):
        batch = min(64, repetitions - start)
        weights = np.empty((batch, n), dtype=np.float64)
        for row in weights:
            row[:] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        yield from (weights @ base).tolist()


def _percentiles(values):
    # Linear interpolation between zero-based order statistics at (n-1)p.
    values = sorted(values)
    result = {}
    for tag, p in (('p025', 0.025), ('p50', 0.5), ('p975', 0.975)):
        if not values:
            result[tag] = None
            continue
        i = p * (len(values) - 1)
        lo = floor(i)
        hi = min(lo + 1, len(values) - 1)
        result[tag] = values[lo] + (i - lo) * (values[hi] - values[lo])
    return result


def bootstrap(eligible, groups, scores, repetitions, seed, smoke, label, writer):
    stats = defaultdict(list)
    if eligible and repetitions:
        matrix = _group_matrix(eligible, groups, scores)
        for draw, vec in enumerate(_resample(matrix, repetitions, seed, smoke)):
            i, n = 1, int(vec[0])
            for d, b in SETTINGS:
                # min_w mean_G(max_v u_G(v) - u_G(w)) is Delta. Computing the
                # regret before summing avoids cancellation at exact zero.
                opt = vec[i] / n
                i += 1
                end = i + len(WORDS[d, b])
                gap = min(vec[i:end]) / n
                i = end
                metrics = dict(mean_graph_optimum=opt, shared_optimum=opt-gap, delta=gap)
                writer.writerow(dict(**label, D=d, b=b, draw=draw, graphs=n, **metrics))
                for name, value in metrics.items():
                    stats[d, b, name].append(value)
    for d, b in SETTINGS:
        for name in ('mean_graph_optimum', 'shared_optimum', 'delta'):
            values = stats[d, b, name]
            yield dict(**label, D=d, b=b, metric=name, draws=len(values), seed=seed,
                       **_percentiles(values))


def _beta(eligible, scores, label):
    by_graph = []
    levels = {0}
    for r in eligible:
        score = scores[r.line]
        counts = {v['beta']: v['newly_separated'] for v in score['beta_levels']}
        levels.update(counts)
        counts['inf'] = score['beta_inf']
        by_graph.append((r.q, counts))
    for j in [*sorted(levels), 'inf']:
        mean = _mean(Fraction(c.get(j, 0), q) for q, c in by_graph)
        yield dict(**label, beta=j, pairs=sum(c.get(j, 0) for _, c in by_graph),
                   **_number('mean_graph_fraction', mean))


def _audit(root, records, groups, scores):
    members = defaultdict(Counter)
    with (root / 'E4_graphs.jsonl').open('w', encoding='utf-8') as f:
        for r in records:
            group = groups.get(r.line)
            if group is not None:
                members[group][r.split] += 1
                members[group][r.split + '_eligible'] += int(r.q > 0)
            detail = dict(line=r.line, id=r.uid, split=r.split, status=r.status, issue=r.issue,
                          topology=group, n=r.n if not r.issue else None,
                          edges=len(r.bonds) if not r.issue else None,
                          q=r.q if not r.issue else None)
            detail.update(scores.get(r.line, {}))
            f.write(json.dumps(detail, separators=(',', ':')) + '\n')
    with (root / 'E4_topologies.csv').open('w', encoding='utf-8', newline='') as f:
        fields = [*SPLITS, *(s + '_eligible' for s in SPLITS)]
        writer = csv.writer(f)
        writer.writerow(['topology', *fields, 'cross_split'])
        for k, c in sorted(members.items()):
            writer.writerow([k, *(c[name] for name in fields), int(sum(c[s] > 0 for s in SPLITS) > 1)])
    return dict(groups=len(members),
                cross_split_groups=sum(sum(c[s] > 0 for s in SPLITS) > 1 for c in members.values()),
                train_overlap={s: sum(c[s] for c in members.values() if c['train']) for s in ('val', 'test')})


def reports(root, records, groups, scores, repetitions, seed, smoke):
    audit = _audit(root, records, groups, scores)
    panels, words, beta, stability = [], [], [], []
    training = {groups[r.line] for r in records if r.split == 'train' and not r.issue}
    with (root / 'E4_bootstrap_draws.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['variant', 'split', 'D', 'b', 'draw', 'graphs',
                                               'mean_graph_optimum', 'shared_optimum', 'delta'])
        writer.writeheader()
        for variant in ('all', 'exclude_train_topology'):
            selected = {}
            splits = SPLITS if variant == 'all' else ('val', 'test')
            for split in splits:
                label = dict(variant=variant, split=split)
                source = [r for r in records if r.split == split]
                valid = [r for r in source if not r.issue]
                kept = [r for r in valid if variant == 'all' or groups[r.line] not in training]
                eligible = [r for r in kept if r.q]
                counts = dict(input_rows=len(source), invalid=len(source)-len(valid),
                              removed_train_overlap=len(valid)-len(kept),
                              empty=len(kept)-len(eligible), eligible=len(eligible),
                              eligible_topologies=len({groups[r.line] for r in eligible}))
                for setting in SETTINGS:
                    d, b = setting
                    result, means = panel(eligible, scores, setting, selected.get(setting))
                    if split == 'val':
                        selected[setting] = result['hindsight_word']
                    panels.append(dict(**label, D=d, b=b, **counts, **result))
                    words.extend(dict(**label, D=d, b=b, **item) for item in means)
                beta.extend(_beta(eligible, scores, label))
                stability.extend(bootstrap(eligible, groups, scores, repetitions,
                                           seed * len(SPLITS) + SPLITS.index(split), smoke,
                                           label, writer))
    primary = [p for p in panels if p['variant'] == 'all' and p['split'] != 'train'
               and (p['D'], p['b']) == SETTINGS[0]]
    for name, rows in [('table3', primary), ('panels', panels), ('words', words),
                       ('beta', beta), ('bootstrap', stability)]:
        _csv(root / ('E4_' + name + '.csv'), rows)
    return dict(topologies=audit, table3=primary)
