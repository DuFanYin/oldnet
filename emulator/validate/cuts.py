"""The cuts (emulator/kernel/netns.py, cut): who hears whom before, while and after paths are cut (python -m
emulator.validate cuts). Every node sends each other one a small datagram every PERIOD (talk(), this module run in
the node); of each phase the pairs heard must be all but those cut, once what was on its way has come."""

import json
import socket
import sys
import time
from collections.abc import Sequence

from common.record import ExperimentTest
from emulator.cluster.config import Nodes, nodes_config
from emulator.host.this_host import CORES5
from emulator.kernel import netns
from emulator.lifecycle import collect, emulated
from emulator.validate.common import start_at
from emulator.validate.network import lossless

PORT, PERIOD = 7000, 0.02
PHASE, SETTLED = 1.0, 0.2  # s: a phase, and what of it goes by before it is looked at (over a datagram's way)
# each phase's cuts, by number: (a, b, oneway)
PHASES: tuple[dict[int, tuple[tuple[int, ...], tuple[int, ...], bool]], ...] = (
    {},
    {0: ((0,), (1, 2, 3, 4), False)},
    {},
    {1: ((0, 1), (2,), True), 2: ((1, 3), (2, 4), False)},
    {2: ((1, 3), (2, 4), False)},
    {},
)


def talk(me: int, ips: Sequence[str], start: int, seconds: float) -> None:
    """in node me: to every other each PERIOD from start (CLOCK_MONOTONIC ns), until seconds later; what was heard, as
    JSON: {from: [when, s since start]}"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((ips[me], PORT))
    heard: dict[int, list[float]] = {i: [] for i in range(len(ips)) if i != me}
    of = {ip: i for i, ip in enumerate(ips)}
    n = 0
    while (now := (time.monotonic_ns() - start) / 1e9) < seconds:
        if now >= n * PERIOD:
            n += 1
            for i in heard:
                s.sendto(b"x", (ips[i], PORT))
            continue
        s.settimeout(max(0.0005, n * PERIOD - now))
        try:
            _, (ip, _) = s.recvfrom(64)
            heard[of[ip]].append((time.monotonic_ns() - start) / 1e9)
        except TimeoutError:
            pass
    print(json.dumps(heard))


def cuts(t: ExperimentTest) -> None:
    """each phase's pairs heard against those its cuts leave; RuntimeError if any is another"""
    with emulated(t, lossless(nodes_config("cuts5", Nodes(5, "pi5", t.cpus or CORES5)))) as emu:
        nodes = emu.cluster.nodes
        ips, start = [n.ip for n in nodes], start_at()
        talks = [sys.executable, "-m", "emulator.validate.cuts"]
        ps = {
            n.id: emu.spawn(t, n.id, [*talks, n.id, ",".join(ips), start, PHASE * len(PHASES)], "talk") for n in nodes
        }
        for k, (was, now) in enumerate(zip(PHASES, PHASES[1:], strict=False)):
            time.sleep(max(0.0, start / 1e9 + (k + 1) * PHASE - time.monotonic()))
            for no in was.keys() - now.keys():
                netns.heal(emu.cluster, no, *was[no])
            for no in now.keys() - was.keys():
                netns.cut(emu.cluster, no, *now[no])
        heard = collect(ps)
    bad = 0
    for k, cut in enumerate(PHASES):
        cut_pairs = {(x, y) for a, b, _ in cut.values() for x in a for y in b}
        cut_pairs |= {(y, x) for a, b, oneway in cut.values() if not oneway for x in a for y in b}
        got = {
            (int(x), y)
            for y, by in heard.items()
            for x, at in by.items()
            if any(k * PHASE + SETTLED <= s < (k + 1) * PHASE for s in at)
        }
        want = {(x, y) for x in ps for y in ps if x != y} - cut_pairs
        bad += got != want
        t.log(
            f"  phase {k}, {len(cut_pairs)} of {len(ps) * (len(ps) - 1)} ways cut: "
            + (
                "the others heard, none of those"
                if got == want
                else f"WRONG: heard though cut {sorted(got - want)}, not heard {sorted(want - got)}"
            )
        )
    t.data["cuts"] = {"phases": len(PHASES), "wrong": bad}
    if bad:
        raise RuntimeError(f"{bad} phases of the cuts are wrong")


if __name__ == "__main__":
    talk(int(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3]), float(sys.argv[4]))
