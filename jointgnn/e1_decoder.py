"""The finite decoder and online controller in the stronger draft's Appendix.

The observation builder alone touches pair indices. The local decision receives
only signatures, marks and the legal bags. No construction roles enter a state.
"""
from typing import NamedTuple


class State(NamedTuple):
    phase: int                 # 0 initial, 1 second decision, 2 all later decisions
    signatures: tuple          # fixed after round 1
    marks: bytes               # 0 absent, 1 marked Q=0 (or output), 2 marked Q=1
    fresh: bytes               # one byte per ordered pair

    def record(self):
        return dict(phase=self.phase, signatures=self.signatures, marks=list(self.marks),
                    fresh=list(self.fresh))


def initial(size):
    return State(0, (), bytes(size), bytes(size))


def choose(s):
    """Return the next action and the OR bit, before computing any update."""
    if s.phase == 0:
        return "W", None
    if s.phase == 1:
        bit = any(sig[:3] == (0, 2, 3) for sig in s.signatures)
        return ("W" if bit else "F"), bit
    bit = any(fresh and mark == 2 and sig[0] == 2
              for sig, mark, fresh in zip(s.signatures, s.marks, s.fresh))
    return ("F" if bit else "W"), bit


def _score(sig):
    if sig == (2, 1, 4, 0):
        return -1
    return int(sig == (2, 1, 5, 0))


def _decide(own, pooled, b22, joint, joint22):
    """Mark one previously unmarked target. Joint arguments are None under W."""
    h, c, z, m = own
    incoming = None
    if h == 2:
        diag_degrees = [sig[1] for sig, _ in pooled if sig[0] == 0]
        if not (c == 1 and z >= 3 and len(diag_degrees) == 2 and min(diag_degrees) >= 4
                and (2, 1, 1, 0) not in b22
                and (m or z >= 6 or (2, 1, 2, 0) in b22)):
            return 0
        if (2, 1, 3, 0) in b22:
            incoming = 0
        elif joint22 is not None and sum(_score(a) * _score(b) for a, b in joint22) == -2:
            incoming = 1
    elif h == 1:
        # No depth flag is used here. These tests also run on D >= 3 inputs.
        if z == 1 and any(t[2] == 2 for t in b22):
            return 1
        if z == 2 and joint22 is not None and all({a[2], b[2]} == {2, 3} for a, b in joint22):
            return 1
    else:
        return 0
    if incoming is None:
        senders = [mark for sig, mark in pooled if sig[0] == 2 and mark]
        if len(senders) != 1:
            return 0
        if senders[0] == 1:
            incoming = 0
        elif joint is not None and any(
                (a[0] == 2 and ma == 2 and b[2] % 2) or (b[0] == 2 and mb == 2 and a[2] % 2)
                for (a, ma), (b, mb) in joint):
            incoming = 1
        else:
            return 0
    return 1 + int(h == 2 and (m == 3 or (m == 0 and z == 5 + incoming)))


def step(p, state, action):
    if action not in ("W", "F"):
        raise ValueError("Unknown action")
    if state.phase == 0:
        signatures = []
        for h, cells in zip(p.dim, p.groups):
            counts = {r: len(rows) for r, rows in cells}
            signatures.append((h, counts.get(4, 0), counts.get(8, 0),
                               counts.get(5, 0) + counts.get(7, 0)))
        return State(1, tuple(signatures), state.marks, state.fresh)
    old = tuple(zip(state.signatures, state.marks))
    marks = bytearray(state.marks)
    fresh = bytearray(len(marks))
    for i, (sig, mark) in enumerate(old):
        if mark or sig[0] == 0:
            continue
        # Pool only the information used by the local map. Sorting removes the
        # witness order. Under W, no row of paired old leg states is built.
        cells = p.groups[i]
        pooled = sorted(old[u] for _, cell in cells for row in cell for u in row)
        b22 = sorted(old[u][0] for r, cell in cells if r == 8 for row in cell for u in row)
        joint = joint22 = None
        if action == "F":
            joint = [(old[u], old[v]) for _, cell in cells for u, v in cell]
            joint22 = [(old[u][0], old[v][0]) for r, cell in cells if r == 8 for u, v in cell]
        marks[i] = _decide(sig, pooled, b22, joint, joint22)
        fresh[i] = int(bool(marks[i]))
    return State(2, state.signatures, bytes(marks), bytes(fresh))
