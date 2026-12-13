"""Where an emulated run's processes go: which of the emulator's nodes (each pinned to one thread) each node process
runs in, how many of the emulator's nodes to bring up, the threads the run itself keeps to. A node needs its thread a
few percent of a step (its padding is slept, model/pad.h), so a stage's nodes are spread evenly over the threads
(place()); a burner on each thread, which slows the core's other thread, so never both threads of a core in --cpus
(refusal()), by default one thread of each core of CCDS but the container's first (left to the run itself and the
host). Pure functions: the CPU topology comes in as a map {cpu: (ccd, core)} (emulator.cpus.topology()), so that
they can be tried on any."""
from fractions import Fraction

from emulator.stats import fmt_list

CCDS = (0, 1, 2)        # one thread of each of their cores, but the container's first core's


class NoRoom(Exception):
    """the threads cannot hold the nodes as the placement must put them"""


def default_cpus(core_of):
    """--cpus when not given, and why: core_of is the container's CPUs' {cpu: (ccd, core)}"""
    first = core_of[min(core_of)] if core_of else None
    mine = {}
    for c in sorted(core_of):
        if core_of[c][0] in CCDS and core_of[c] != first:
            mine.setdefault(core_of[c], c)
    return fmt_list(mine.values()), (f"the default: one thread of each core of CCD {fmt_list(CCDS)} but the first, "
                                     f"of the container's CPUs")


def refusal(cpus, core_of):
    """why the threads cpus cannot carry the nodes (core_of: their {cpu: (ccd, core)}), or None"""
    by_core = {}
    for c in sorted(set(cpus)):
        by_core.setdefault(core_of[c], []).append(c)
    both = [fmt_list(v) for v in by_core.values() if len(v) > 1]
    if both:
        return (f"--cpus holds both threads of {len(both)} core(s) ({'; '.join(both[:6])}): a burner or a node on a "
                f"core's other thread slows a node's CPU work; give one thread of each core")
    return None


def emulated_nodes(n, threads):
    """the emulator's nodes for n processes on that many threads, and the share of a thread each: as many
    as there are, or with more processes than threads the fewest whole rows of the threads"""
    if n <= threads:
        return n, Fraction(1)
    rows = -(-n // threads)
    return rows * threads, Fraction(1, rows)


def leaves_of(slot, count, N, S, P, clients, stages_per_leaf):
    """Each of the emulator's count nodes' access switch, for a topology of several (--topology): the access
    switches do not route multicast, so a stage's partial sums reach only its nodes on the sender's switch
    (docs/emulator.md), and every node of a stage goes under one switch: node process n (in the emulator's node
    slot[n]) under its home stage's, (n mod S) // P, stages_per_leaf stages a switch in order; the clients (in the
    emulator's nodes N, N + 1, ...) under the first; the emulator's nodes no process has over the switches in
    turn. A node that takes over a shard of a stage under another switch gets that stage's partial sums, and
    they its, in datagrams of their own (protocol/push.cpp)."""
    switches = -(-(S // P) // stages_per_leaf)
    out = [None] * count
    for n in range(N):
        out[slot[n]] = ((n % S) // P) // stages_per_leaf
    for c in range(N, N + clients):
        out[c] = 0
    rest = [s for s in range(count) if out[s] is None]
    for i, s in enumerate(rest):
        out[s] = i % switches
    return out


def interleaved(spread, count):
    """the CPU of each of count emulator nodes placed interleave (node s on thread s mod T of the spread order)"""
    return [spread[s % len(spread)] for s in range(count)]


def place(cpu, N, S, P, clients):
    """Which of the emulator's nodes each node process runs in (cpu[s] the thread of the emulator's node s): a
    node's thread is busy only a few percent of a step (about 2% of a decode step, as pad-bench measures it), so
    the nodes of a stage, which compute at once, need not have a thread or a core each; they are spread evenly
    over the threads, so that no thread has many more of them than another. In each stage, the largest first,
    each node goes on the thread with the fewest of the stage's nodes, of those the one with the most of the
    emulator's nodes left. The clients' nodes are theirs (client k, process N + k, in the emulator's node
    N + k). Returns the slots and the most nodes of one stage on a thread; NoRoom if the threads are too few."""
    free = {}
    for s in reversed(range(len(cpu))):
        if not N <= s < N + clients:
            free.setdefault(cpu[s], []).append(s)
    stages = {}
    for n in range(N):
        stages.setdefault((n % S) // P, []).append(n)
    slot, most = [None] * N, 0
    for g in sorted(stages, key=lambda g: (-len(stages[g]), g)):
        on = dict.fromkeys(free, 0)
        for n in stages[g]:
            room = [t for t in free if free[t]]
            if not room:
                raise NoRoom("no room left on the threads (--cpus)")
            t = min(room, key=lambda t: (on[t], -len(free[t]), t))
            slot[n] = free[t].pop()
            on[t] += 1
        most = max(most, max(on.values()))
    if None in slot or len(set(slot)) < N:
        raise NoRoom("a node without a place, or two in one")
    return slot, most


def runner_cpus(allowed, nodes, core_of):
    """the CPUs of allowed (the container's) off the nodes' cores: neither a node's thread nor its other thread
    (core_of: {cpu: (ccd, core)} of both sets)"""
    taken = {core_of[c] for c in nodes}
    return sorted(c for c in allowed if core_of[c] not in taken)


def calibration_core(cpus, busy, sibling_of, bar):
    """Of cpus (one thread of each of the nodes' cores), the one to measure the products' costs on before the nodes
    start (procs.products()): the one whose core was the least busy (the busier of its two threads; busy: {cpu:
    share}), if neither of its threads was busier than bar; None if no core was so quiet"""
    quiet = [(max(busy.get(c, 0), busy.get(sibling_of.get(c), 0)), c) for c in cpus]
    quiet = [(b, c) for b, c in quiet if b <= bar]
    return min(quiet)[1] if quiet else None
