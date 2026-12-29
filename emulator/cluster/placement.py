"""Where nodes go: CPUs in the order nodes are laid onto them (each CPU's CCD and core: emulator/host/facts.py,
ccd_and_core_of). In pin mode each node is pinned to one logical CPU (several nodes per CPU when a node gets less than a
whole CPU) or to several CPUs (when it gets more), or to the CPUs the config gives it (nodes.cpus_each); in quota mode
every node may run on all the experiment's CPUs and cpu.max limits it."""

import math
from collections.abc import Mapping
from fractions import Fraction

PLACEMENTS = ("ccd", "spread")


def order(cpus: list[int], info: Mapping[int, tuple[int, int]], placement: str) -> list[int]:
    """Logical CPUs in the order nodes are laid onto them.

    ccd:       both threads of a core next to each other, cores in order, CCD by CCD
    spread:    first thread of every core, then the second threads
    """
    by_core: dict[tuple[int, int], list[int]] = {}
    for c in sorted(cpus):
        by_core.setdefault(info[c], []).append(c)
    cores = sorted(by_core)  # (ccd, core) in order
    if placement == "ccd":
        return [c for k in cores for c in by_core[k]]
    if placement == "spread":
        width = max(len(v) for v in by_core.values())
        return [by_core[k][t] for t in range(width) for k in cores if t < len(by_core[k])]
    raise ValueError(placement)


def laid(shares: list[Fraction]) -> tuple[list[Fraction], Fraction]:
    """Where each node begins along the CPUs laid end to end, and where the last ends: nodes of less than a CPU side by
    side on one while it has room for them, a node of whole CPUs on CPUs of its own. shares: share_of()'s, by node"""
    begins, at = [], Fraction(0)
    for share in shares:
        if at % 1 + min(share, Fraction(1)) > 1:  # no room on what is left of this CPU
            at = Fraction(math.ceil(at))
        begins.append(at)
        at += share
    return begins, at


def place(
    shares: list[Fraction], cpus: list[int], info: Mapping[int, tuple[int, int]], placement: str, mode: str
) -> list[list[int]]:
    """Per-node CPU lists; shares: each node's CPU share (a Fraction)."""
    if mode == "quota":
        return [list(cpus)] * len(shares)
    seq = order(cpus, info, placement)
    return [seq[int(at) : int(at) + max(1, int(share))] for at, share in zip(laid(shares)[0], shares, strict=True)]


def share_of(value: str | float) -> Fraction:
    """CPU share from the config: 1/k or a whole number of CPUs."""
    f = Fraction(value).limit_denominator(1024)
    if f <= 0:
        raise ValueError("must be positive")
    if f < 1 and f.numerator != 1:
        raise ValueError("below 1 it must be 1/k (0.5, 0.25, 0.125, ...) so nodes divide CPUs evenly")
    if f >= 1 and f.denominator != 1:
        raise ValueError("above 1 it must be a whole number of CPUs")
    return f
