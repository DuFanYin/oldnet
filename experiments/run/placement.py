"""Where an emulated run's processes go: the hardware thread each node and requester is pinned to (place()), and the
CPUs that the run itself keeps to (runner_cpus()). The nodes' threads are by default one of each core, since a burner
slows its core's other thread; both may be given: the device's time is charged by calibrated costs, so a busy core only
makes steps end later than due, which the report says. Pure functions: the CPU topology comes in as a map {cpu: (ccd,
core)} (emulator.host.facts.ccd_and_core_of())."""
from collections.abc import Iterable, Sequence

from common.ranges import fmt_list
from emulator.host.this_host import RUN_CCDS

Places = dict[int, tuple[int, int]]     # by CPU: its CCD and its core


def default_cpus(core_of: Places) -> tuple[str, str]:
    """--cpus when not given, and why: core_of is the container's CPUs' {cpu: (ccd, core)}"""
    first = core_of[min(core_of)] if core_of else None
    mine: dict[tuple[int, int], int] = {}
    for c in sorted(core_of):
        if core_of[c][0] in RUN_CCDS and core_of[c] != first:
            mine.setdefault(core_of[c], c)
    return fmt_list(mine.values()), (f"the default: one thread of each core of CCD {fmt_list(RUN_CCDS)} but the first, "
                                     f"of the container's CPUs")


def place(spread: Sequence[int], N: int, S: int, P: int, requesters: int) -> tuple[list[int], int]:
    """The thread of each process, and the most nodes of one stage on a thread. The processes are N nodes of S shards in
    stages of P, then the requesters (requester k is process N + k); spread: the threads, one of every core first
    (emulator.cluster.placement.order). With no more processes than threads, process i is on spread[i]. Else every
    thread holds ceil(n / T) of the n processes at most, and a stage's nodes, which compute at once, are spread evenly:
    stage by stage, the largest first, each node goes on the thread with the fewest of the stage's nodes, of those the
    one with the most room left."""
    T, n = len(spread), N + requesters
    if n <= T:
        return list(spread[:n]), 1
    room = dict.fromkeys(spread, -(-n // T))
    thread = [-1] * n
    for k in range(requesters):
        thread[N + k] = spread[(N + k) % T]
        room[thread[N + k]] -= 1
    stages: dict[int, list[int]] = {}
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


def runner_cpus(allowed: Iterable[int], nodes: Iterable[int], core_of: Places) -> list[int]:
    """the CPUs of allowed (the container's) off the nodes' cores: neither a node's thread nor its other thread
    (core_of: {cpu: (ccd, core)} of both sets)"""
    taken = {core_of[c] for c in nodes}
    return sorted(c for c in allowed if core_of[c] not in taken)


def calibration_core(cpus: Iterable[int], busy: dict[int, float], sibling_of: dict[int, int | None],
                     bar: float) -> int | None:
    """Of cpus (the nodes' threads), the one to measure the device's costs on before the nodes start
    (calibration.calibrate()): the one whose core was the least busy (the busier of its two threads; busy: {cpu:
    share}), if neither of its threads was busier than bar; None if no core was so quiet"""
    def busiest(c: int) -> float:
        other = sibling_of.get(c)
        return max(busy.get(c, 0), 0 if other is None else busy.get(other, 0))

    quiet = [(b, c) for b, c in ((busiest(c), c) for c in cpus) if b <= bar]
    return min(quiet)[1] if quiet else None
