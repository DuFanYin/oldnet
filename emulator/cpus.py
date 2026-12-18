"""CPU topology and node placement.

Reads which physical core and which L3 rack (CCD) each logical CPU belongs to,
and assigns CPUs to nodes. In pin mode each node is pinned to one logical CPU
(several nodes per CPU when a node gets less than a whole CPU) or to several
CPUs (when it gets more); in quota mode every node may run on all the
experiment's CPUs and cpu.max limits it.
"""
from fractions import Fraction
from pathlib import Path

from emulator.stats import parse_list

SYS = Path("/sys/devices/system/cpu")


def ccd_and_core_of(cpus):
    """{cpu: (ccd, core)} for the given logical CPUs; ccd is the L3 cache id."""
    info = {}
    for c in cpus:
        d = SYS / f"cpu{c}"
        core = int((d / "topology/core_id").read_text())
        l3 = d / "cache/index3/id"
        ccd = int(l3.read_text()) if l3.exists() else 0
        info[c] = (ccd, core)
    return info


def sibling(cpu):
    """the other hardware thread of cpu's core, or None"""
    p = SYS / f"cpu{cpu}" / "topology" / "thread_siblings_list"
    others = [c for c in parse_list(p.read_text()) if c != cpu] if p.exists() else []
    return others[0] if others else None


def order(cpus, info, placement):
    """Logical CPUs in the order nodes are laid onto them.

    pack, ccd: both threads of a core next to each other, cores in order, CCD by CCD
    spread:    first thread of every core, then the second threads
    (interleave: as spread)
    """
    by_core = {}
    for c in sorted(cpus):
        by_core.setdefault(info[c][:2], []).append(c)
    cores = sorted(by_core)                       # (ccd, core) in order
    if placement in ("pack", "ccd"):
        return [c for k in cores for c in by_core[k]]
    if placement in ("spread", "interleave"):
        width = max(len(v) for v in by_core.values())
        return [by_core[k][t] for t in range(width) for k in cores if t < len(by_core[k])]
    raise ValueError(placement)


def place(n_nodes, share, cpus, info, placement, mode):
    """Per-node CPU lists. share is the CPU share per node (a Fraction).

    interleave (share at most 1): node i on the CPU i mod n in the spread order, so nodes next to each
    other are on different cores (a stage's nodes compute at once; stages take turns)"""
    if mode == "quota":
        return [list(cpus)] * n_nodes
    if placement == "interleave":
        if share > 1:
            raise ValueError(f"placement interleave: one thread or a share of one per node, not {share}")
        seq = order(cpus, info, "spread")
        return [[seq[i % len(seq)]] for i in range(n_nodes)]
    seq = order(cpus, info, placement)
    if share >= 1:
        k = int(share)
        return [seq[i * k:(i + 1) * k] for i in range(n_nodes)]
    per_cpu = int(1 / share)                      # nodes sharing one logical CPU
    return [[seq[i // per_cpu]] for i in range(n_nodes)]


def share_of(value):
    """CPU share from the config: 1/k or a whole number of CPUs."""
    f = Fraction(value).limit_denominator(1024)
    if f <= 0:
        raise ValueError("must be positive")
    if f < 1 and f.numerator != 1:
        raise ValueError("below 1 it must be 1/k (0.5, 0.25, 0.125, ...) so nodes divide CPUs evenly")
    if f >= 1 and f.denominator != 1:
        raise ValueError("above 1 it must be a whole number of CPUs")
    return f
