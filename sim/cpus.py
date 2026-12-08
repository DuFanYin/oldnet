"""CPU topology and node placement.

Reads which physical core and which L3 domain (CCD) each logical CPU belongs to,
and assigns CPUs to nodes. In share mode each node is pinned to one logical CPU
(several nodes per CPU when a node gets less than a whole CPU) or to several
CPUs (when it gets more); in quota mode every node may run on all the
experiment's CPUs and cpu.max limits it.
"""
from fractions import Fraction
from pathlib import Path

SYS = Path("/sys/devices/system/cpu")


def parse_list(s):
    """'0-7,32-39' -> [0..7, 32..39]"""
    out = []
    for part in s.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        else:
            out.append(int(part))
    return out


def fmt_list(cpus):
    """[0,1,2,5] -> '0-2,5'"""
    cpus = sorted(cpus)
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def topology(cpus):
    """{cpu: (ccd, core)} for the given logical CPUs; ccd is the L3 cache id."""
    info = {}
    for c in cpus:
        d = SYS / f"cpu{c}"
        core = int((d / "topology/core_id").read_text())
        l3 = d / "cache/index3/id"
        ccd = int(l3.read_text()) if l3.exists() else 0
        info[c] = (ccd, core)
    return info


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
    other are on different cores (a split group's nodes compute at once; groups take turns)"""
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
