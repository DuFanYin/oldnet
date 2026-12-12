"""Where an emulated run's processes go: which of the emulator's nodes (each pinned to one thread) each node process
runs in, how many of the emulator's nodes to bring up, the threads the run itself keeps to; and the padding's mode
(Padding), which decides the CPUs, the bandwidth cap, the burners and the placement. Pure functions: the CPU
topology comes in as a map {cpu: (ccd, core)} (emulator.cpus.topology()), so that they can be tried on any."""
from fractions import Fraction

from emulator.stats import fmt_list

DUO_CPUS = "0-23,32-38,40-46,48-54"     # CCD 0-2, 15 threads each (docs/results/fewest-nodes.md)
SLEPT_CCDS = (0, 1, 2)  # padding slept: one thread of each of their cores, but the container's first core's
EXTRA_ROWS = 2          # padding spun: the emulator's nodes beyond the processes, rows of the threads (placement())


class NoRoom(Exception):
    """the threads cannot hold the nodes as the placement must put them"""


class Padding:
    """The padding's mode and what follows from it. Slept (the default): a node needs its thread a few percent of
    a step, so a stage's nodes are spread evenly over the threads (placement_slept()); no bandwidth cap (the
    padding charges the device's memory time); a burner on each thread, which slows the core's other thread, so
    never both threads of a core in --cpus, by default one thread of each core of SLEPT_CCDS but the container's
    first (left to the run itself and the host); no rows more than needed. Spun (--pad-spin, to compare with): a
    node keeps its thread busy through its padding, so a stage's nodes, which compute at once, each want a
    thread, the first ones a core (placement()); the bandwidth capped by resctrl (not for host); --cpus by
    default DUO_CPUS; the emulator EXTRA_ROWS rows of the threads larger. The spun padding is sensitive to what
    runs on its core's other thread, and its speed follows the host core's clock all the time."""

    def __init__(self, slept):
        self.slept = slept
        self.name = "slept" if slept else "spun"
        self.burn = slept
        self.extra_rows = 0 if slept else EXTRA_ROWS

    def rdt(self, device):
        """whether resctrl caps the nodes' memory bandwidth"""
        return not self.slept and device != "host"

    def default_cpus(self, core_of):
        """--cpus when not given, and why: core_of is the container's CPUs' {cpu: (ccd, core)}"""
        if not self.slept:
            return DUO_CPUS, "the default: CCD 0-2's 45 threads"
        first = core_of[min(core_of)] if core_of else None
        mine = {}
        for c in sorted(core_of):
            if core_of[c][0] in SLEPT_CCDS and core_of[c] != first:
                mine.setdefault(core_of[c], c)
        return fmt_list(mine.values()), (f"padding slept, the default: one thread of each core of CCD "
                                         f"{fmt_list(SLEPT_CCDS)} but the first, of the container's CPUs")

    def refusal(self, cpus, core_of):
        """why the threads cpus cannot carry this mode's nodes (core_of: their {cpu: (ccd, core)}), or None"""
        if not self.slept:
            return None
        by_core = {}
        for c in sorted(set(cpus)):
            by_core.setdefault(core_of[c], []).append(c)
        both = [fmt_list(v) for v in by_core.values() if len(v) > 1]
        if both:
            return (f"padding slept: --cpus holds both threads of {len(both)} core(s) ({'; '.join(both[:6])}): a "
                    f"burner or a node on a core's other thread slows a node's CPU work; give one thread of each core")
        return None

    def place(self, cpu, core_of, N, S, P, clients, burners):
        """the slots (placement() or placement_slept()) and the lines that say how they came out"""
        if self.slept:
            slot, most = placement_slept(cpu, N, S, P, clients)
            return slot, [f"  placement (padding slept): a stage's nodes spread over the threads, at most {most} on "
                          f"one; a burner on each of {burners} threads"]
        slot, shared, pairs = placement(cpu, core_of, N, S, P, clients)
        return slot, self.lines(N, S, shared, pairs)

    def one_each(self, N, S, burners):
        """the lines for one of the emulator's nodes a process (as many threads as processes)"""
        if self.slept:
            return [f"  placement (padding slept): a stage's nodes spread over the threads, at most 1 on one; a "
                    f"burner on each of {burners} threads"]
        return self.lines(N, S, 0, [])

    @staticmethod
    def lines(N, S, shared, pairs):
        out = []
        if N > S:
            out.append(f"  placement: stages' first nodes on a core with another node of their stage: {shared}")
        if pairs:
            out.append(f"  placement: two nodes of a stage, neither a first one, on one thread: {len(pairs)} threads ("
                       + ", ".join(f"{n1}+{n2}" for n1, n2 in pairs) + ")")
        return out


def emulated_nodes(n, threads, extra_rows):
    """the emulator's nodes for n processes on that many threads, and the share of a thread each: as many
    as there are, or with more processes than threads whole rows of the threads, extra_rows more than
    needed (placement(): with one, 448 nodes and a client did not fit; with two, 512 nodes have the fewest
    pairs)"""
    if n <= threads:
        return n, Fraction(1)
    rows = -(-n // threads) + extra_rows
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


def placement(cpu, core_of, N, S, P, clients):
    """Which of the emulator's nodes each node process runs in, when they share threads (placement
    interleave: the emulator's node s on thread s mod T of the spread order; cpu[s] its thread, core_of
    each thread's (ccd, core)). The emulator has more nodes than there are processes (place_of(): whole rows
    of T, EXTRA_ROWS more than needed), so that every thread has as many and each stage can take the threads it
    needs; the clients' are theirs (client k, process N + k, in the emulator's node N + k). The nodes that
    compute at once are a stage's: every node whose shard at the start is one of the stage's (node n's is n
    mod S), its first nodes (the ones that push) and the others, which compute the same steps and send
    nothing unless they take over. Two of them on one thread take turns, as busy as the padding keeps them
    (run 1210-060831-e1: stage 0's nodes 0-14 and 225-239 two to a thread, 360 ms a step against 150), and
    one whose core's other thread is busy too has about 57% of the core (docs/emulator.md; the padding
    spins). So in each stage, the largest first, the first nodes are each on a core no other node of the
    stage is on, the cores with one thread first (those whose other thread is the host's), and the other
    nodes on the threads of whole cores, those whose threads have the most of the emulator's nodes left (so
    that they run out evenly): one a thread, or, with too few, two a thread, two nodes of one shard first.
    A step of those two is a token's only once the shard's first node is gone and one of them pushes;
    then, and for a node that took over on a core whose other thread has a node of the stage, that stage's
    step takes up to twice as long (the pairs are in the log). Returns the slots, how many first nodes are
    on a core with another node of their stage (none), and the pairs of nodes on one thread; NoRoom if the
    threads are too few."""
    total = len(cpu)
    core = {c: core_of[c][:2] for c in set(cpu)}
    free = {}                   # thread -> the emulator's nodes on it that no process has, lowest last
    for s in reversed(range(total)):
        if not N <= s < N + clients:
            free.setdefault(cpu[s], []).append(s)
    threads = {}                # core -> its threads
    for t in sorted(free):
        threads.setdefault(core[t], []).append(t)
    stages = {}
    for n in range(N):
        stages.setdefault((n % S) // P, []).append(n)
    slot, pairs = [None] * N, []
    for g in sorted(stages, key=lambda g: (-len(stages[g]), g)):
        first = [n for n in stages[g] if n < S]
        more = [n for n in stages[g] if n >= S]
        left = {t: len(v) for t, v in free.items()}
        lone = sorted((c for c, ts in threads.items() if len(ts) == 1 and left[ts[0]]),
                      key=lambda c: (-left[threads[c][0]], c))
        whole = [c for c, ts in threads.items() if len(ts) > 1 and any(left[t] for t in ts)]
        # the other nodes' cores: whole ones with room on both threads, a thread for each node if there are
        # cores enough besides those the first nodes need
        theirs = sorted((c for c in whole if all(left[t] for t in threads[c])),
                        key=lambda c: (-min(left[t] for t in threads[c]), c))
        theirs = theirs[:max(0, min(len(whole) - max(0, len(first) - len(lone)), -(-len(more) // 2)))]
        mine = (lone + sorted((c for c in whole if c not in theirs),
                              key=lambda c: (-max(left[t] for t in threads[c]), c)))[:len(first)]
        if len(mine) < len(first):
            raise NoRoom(f"stage {g}: {len(first)} first nodes, {len(mine)} cores with room (--cpus)")
        for n, c in zip(first, mine, strict=True):
            t = max(threads[c], key=lambda t: (left[t], -t))
            slot[n] = free[t].pop()
        room = sorted((t for c in theirs for t in threads[c]), key=lambda t: (-len(free[t]), t))
        twice = max(0, len(more) - len(room))
        if twice > len(room) or any(len(free[t]) < 2 for t in room[:twice]):
            raise NoRoom(f"stage {g}: {len(stages[g])} nodes, too few threads with room (--cpus)")
        by_shard = {}
        for n in more:
            by_shard.setdefault(n % S, []).append(n)
        two = [ns[-2:] for ns in by_shard.values() if len(ns) > 1][:twice]
        rest = [n for n in more if not any(n in p for p in two)]
        while len(two) < twice:             # two nodes of different shards
            two.append([rest.pop(), rest.pop()])
        for (n1, n2), t in zip(two, room[:twice], strict=True):
            slot[n1], slot[n2] = free[t].pop(), free[t].pop()
        for n, t in zip(rest, room[twice:], strict=False):
            slot[n] = free[t].pop()
        pairs += two
    # the check, apart from the above: every node placed, once; on every thread at most two of a stage's
    # nodes, neither a first one; how many first nodes are on a core with another node of their stage
    shared = 0
    if None in slot or len(set(slot)) < N:
        raise NoRoom("a node without a place, or two in one")
    for g in range(-(-min(N, S) // P)):
        nodes = [n for n in range(N) if (n % S) // P == g]
        on_thread = {}
        for n in nodes:
            on_thread.setdefault(cpu[slot[n]], []).append(n)
        if any(len(ns) > 2 or (len(ns) == 2 and min(ns) < S) for ns in on_thread.values()):
            raise NoRoom(f"stage {g} has a first node on a thread with another node, or three on one")
        cores = [core[cpu[slot[n]]] for n in nodes]
        shared += sum(1 for n, c in zip(nodes, cores, strict=True) if n < S and cores.count(c) > 1)
    return slot, shared, pairs


def placement_slept(cpu, N, S, P, clients):
    """Which of the emulator's nodes each node process runs in, with the padding slept (the default; cpu[s]
    the thread of the emulator's node s): a node's thread is busy only a few percent of a step
    (about 2% of a decode step, as pad-bench measures it), so the nodes of a stage, which compute at once,
    need not have a thread or a core each; they are spread evenly over the threads, so that no thread has
    many more of them than another. In each stage, the largest first, each node goes on the thread with the
    fewest of the stage's nodes, of those the one with the most of the emulator's nodes left. The clients'
    nodes are theirs, as in placement(). Returns the slots and the most nodes of one stage on a thread; NoRoom
    if the threads are too few."""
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
