"""An all-reduce in slices, node by node: a round of them drawn, and what those lost once add.

a round   every node provides each other its slice, one after another on its uplink; a node goes on with the last of
          those it is given. Two rounds make an all-reduce: each node adds one slice of all, then all have all slices
lost      a slice lost is had by its copy, which leaves its sender behind the whole round; a slice of several pieces
          that lost one, by its parity, a piece, which leaves there too
"""

import functools
import random


def round_of(
    send: list[float],
    each: float,
    way: float,
    max_jitter: float,
    rng: random.Random,
    to_next: bool = False,
    work: float = 0.0,
    lost: float = 0.0,
    lost_rng: random.Random | None = None,
    copy: float | None = None,
) -> list[float]:
    """When each node has the last of its slices, taken in turn on its core, `work` ms each. Node s provides from
    send[s] on, `each` ms a slice, first to the node next to it; to_next: to the nodes of another stage, its own rank's
    too. A share `lost` comes by its copy alone, `copy` ms on the link each (None: as long as the slice)."""
    P, first = len(send), 0 if to_next else 1
    came: list[list[float]] = [[] for _ in range(P)] if to_next else [[t] for t in send]
    whole = (P - first) * each
    for s, t in enumerate(send):
        for i in range(first, P):
            at = t + (i + 1 - first) * each
            arrives = at + way + max_jitter * rng.random()
            if lost_rng and lost_rng.random() < lost:
                behind = at if copy is None else t + (i + 1 - first) * copy
                arrives = behind + whole + way + max_jitter * lost_rng.random()
            came[(s + i) % P].append(arrives)
    if not work:
        return [max(a) for a in came]
    out = []
    for a in came:
        t = 0.0
        for x in sorted(a):
            t = max(t, x) + work
        out.append(t)
    return out


@functools.cache
def repeated_ms(
    P: int,
    each: float,
    way: float,
    max_jitter: float,
    p: float,
    chains: int = 100,
    long: int = 40,
    copy: float | None = None,
) -> float:
    """What the slices lost once add to an all-reduce of two rounds: chains of all-reduces, one begun as each node has
    the one before, against the same draws with none lost. p: a slice's odds of coming by its copy alone; copy: what
    the copy takes on the link, ms (None: as the slice)."""
    ends = []
    for lost in (0.0, p):
        rng, lost_rng, end = random.Random(1), random.Random(2), 0.0
        for _ in range(chains):
            t = [0.0] * P
            for _ in range(2 * long):
                t = round_of(t, each, way, max_jitter, rng, lost=lost, lost_rng=lost_rng, copy=copy)
            end += max(t)
        ends.append(end)
    return (ends[1] - ends[0]) / chains / long
