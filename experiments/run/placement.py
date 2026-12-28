"""Where an emulated run's processes go: the hardware thread each node process and requester runs on (each an emulator
node pinned to it), the threads the run itself keeps to. A node needs its thread a few percent of a step (its padding is
slept), so a stage's nodes are spread evenly over the threads (place()); a burner on each thread, which slows the core's
other thread. By default one thread of each core of CCDS but the container's first (left to the run itself and the
host); both threads of a core if given: the device's time is charged by calibrated costs, not by the host's CPU, so a
busy core only makes steps end later than due, which the report says. Pure functions: the CPU topology comes in as a map
{cpu: (ccd, core)} (emulator.host.ccd_and_core_of()), so that they can be tried on any."""
from emulator.host import fmt_list

CCDS = (0, 1, 2)        # one thread of each of their cores, but the container's first core's


def default_cpus(core_of):
    """--cpus when not given, and why: core_of is the container's CPUs' {cpu: (ccd, core)}"""
    first = core_of[min(core_of)] if core_of else None
    mine = {}
    for c in sorted(core_of):
        if core_of[c][0] in CCDS and core_of[c] != first:
            mine.setdefault(core_of[c], c)
    return fmt_list(mine.values()), (f"the default: one thread of each core of CCD {fmt_list(CCDS)} but the first, "
                                     f"of the container's CPUs")


def place(spread, N, S, P, requesters):
    """The thread of each process, of spread (the threads one of every core first, emulator.config.order "spread"): N
    nodes of S shards in stages of P, then the requesters (requester k is process N + k). With no more processes than
    threads, process i on spread[i]. Else every thread holds ceil(n / T) of the n processes at most, requester k on
    spread[(N + k) mod T]; a node's thread is busy only a few percent of a step (about 2% of a decode step, as pad-bench
    measures it), so the nodes of a stage, which compute at once, need not have a thread or a core each: they are spread
    evenly over the threads, so that no thread has many more of them than another. In each stage, the largest first,
    each node goes on the thread with the fewest of the stage's nodes, of those the one with the most room left. Returns
    the threads by process and the most nodes of one stage on a thread."""
    T, n = len(spread), N + requesters
    if n <= T:
        return list(spread[:n]), 1
    room = dict.fromkeys(spread, -(-n // T))
    thread = [None] * n
    for k in range(requesters):
        thread[N + k] = spread[(N + k) % T]
        room[thread[N + k]] -= 1
    stages = {}
    for i in range(N):
        stages.setdefault((i % S) // P, []).append(i)
    max_per_thread = 0
    for g in sorted(stages, key=lambda g: (-len(stages[g]), g)):
        on = dict.fromkeys(room, 0)
        for i in stages[g]:
            t = min((t for t in room if room[t]), key=lambda t: (on[t], -room[t], t))
            thread[i] = t
            room[t] -= 1
            on[t] += 1
        max_per_thread = max(max_per_thread, max(on.values()))
    return thread, max_per_thread


def runner_cpus(allowed, nodes, core_of):
    """the CPUs of allowed (the container's) off the nodes' cores: neither a node's thread nor its other thread
    (core_of: {cpu: (ccd, core)} of both sets)"""
    taken = {core_of[c] for c in nodes}
    return sorted(c for c in allowed if core_of[c] not in taken)


def calibration_core(cpus, busy, sibling_of, bar):
    """Of cpus (the nodes' threads), the one to measure the device's costs on before the nodes start
    (procs.calibrate()): the one whose core was the least busy (the busier of its two threads; busy: {cpu:
    share}), if neither of its threads was busier than bar; None if no core was so quiet"""
    quiet = [(max(busy.get(c, 0), busy.get(sibling_of.get(c), 0)), c) for c in cpus]
    quiet = [(b, c) for b, c in quiet if b <= bar]
    return min(quiet)[1] if quiet else None
