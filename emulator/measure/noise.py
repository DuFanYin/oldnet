"""What the shared host does on an experiment's CPUs while it runs: CPU time not charged to any node cgroup nor to the
burners (other users, interrupts, softirqs), per run and per thread that nodes are pinned to, and how busy the other
thread of each such core was; the lines that say it, flagged past NOISY and SIBLING_BUSY."""

import os
import statistics
import time
from collections.abc import Sequence
from typing import Any, Self

from common.ranges import parse_list
from common.record import ExperimentTest
from emulator.cluster.cluster import Cluster
from emulator.host import facts
from emulator.kernel import cgroup

NOISY = 0.10  # runs with more CPU busy outside the nodes than this are flagged
SIBLING_BUSY = 0.10  # and node threads whose core's other thread was busier than this (it slows their CPU work:
# with the CPU emulated, not the device's time it is charged, but its steps may end late)


type Noise = dict[str, Any]  # what HostNoise records of a block


def node_usage(cluster: Cluster) -> tuple[dict[str, int], dict[int, int]]:
    """CPU time of the node cgroups (usec): summed ({"usage_usec", "user_usec", "system_usec"}), and
    each node's usage_usec ({node id: usec})"""
    tot = {"usage_usec": 0, "user_usec": 0, "system_usec": 0}
    each = {}
    for n in cluster.nodes:
        v = facts.keyed(cgroup.NODES / n.ns / "cpu.stat")
        for k in tot:
            tot[k] += v.get(k, 0)
        each[n.id] = v.get("usage_usec", 0)
    return tot, each


def thread_use(
    busy: dict[int, float], used: dict[int, float], pinned: dict[int, int], burn: dict[int, float], dt: float
) -> dict[int, dict[str, float]]:
    """Per thread that nodes are pinned to, shares of dt seconds: busy (all of it, from /proc/stat), nodes (every
    node pinned to it, ours), burn (its burner, ours too, at the lowest priority) and others (the rest: other
    users of the host, interrupts and softirqs; not below 0). busy: {cpu: s}; used: {node: s of CPU};
    pinned: {node: the one CPU it is pinned to}; burn: {cpu: s}. Returns {cpu: {busy, nodes, burn, others}}."""
    ours: dict[int, float] = {}
    for i, c in pinned.items():
        ours[c] = ours.get(c, 0.0) + used.get(i, 0.0)
    out = {}
    for c in sorted(ours):
        b, n, u = busy.get(c, 0.0), ours[c], burn.get(c, 0.0)
        out[c] = {
            "busy": round(b / dt, 4),
            "nodes": round(n / dt, 4),
            "burn": round(u / dt, 4),
            "others": round(max(0.0, b - n - u) / dt, 4),
        }
    return out


class HostNoise:
    """While its block runs: the share of CPU time on the experiment's CPUs that no node cgroup and no burner was
    charged (other_cpu: other users of the host, interrupts, softirqs); and per thread that nodes are pinned to, its use
    (thread_use()), how busy the other thread of its core was, and whether nodes are pinned there too. Appended to noise
    (a record's list) as it ends."""

    def __init__(self, noise: list[Noise], cluster: Cluster, tag: str) -> None:
        self.noise, self.cluster, self.tag = noise, cluster, tag
        self.cpus = parse_list(self.cluster.cpu.cpus)
        self.node_cpu = {n.id: parse_list(n.cpus) for n in self.cluster.nodes}

    def __enter__(self) -> Self:
        self.ps, (self.nu, self.each), self.t0 = facts.proc_stat(), node_usage(self.cluster), time.monotonic()
        self.burn = cgroup.burn_usage()
        return self

    def __exit__(self, *exc: object) -> None:
        ps, (nu, each), t1 = facts.proc_stat(), node_usage(self.cluster), time.monotonic()
        tick, dt = os.sysconf("SC_CLK_TCK"), t1 - self.t0
        busy = {c: ticks / tick for c, (ticks, _) in facts.busy_between(self.ps, ps).items()}
        burn = {c: (u - self.burn.get(c, 0)) / 1e6 for c, u in cgroup.burn_usage().items()}  # ours, idle
        other = max(
            0.0,
            sum(busy.get(c, 0.0) for c in self.cpus)
            - (nu["usage_usec"] - self.nu["usage_usec"]) / 1e6
            - sum(burn.values()),
        ) / (len(self.cpus) * dt)
        pinned = {i: cs[0] for i, cs in self.node_cpu.items() if len(cs) == 1}
        used = {i: (each[i] - self.each.get(i, 0)) / 1e6 for i in each}
        threads = []
        for c, x in thread_use(busy, used, pinned, burn, dt).items():
            s = facts.sibling(c)
            threads.append(
                {
                    "cpu": c,
                    **x,
                    "sibling": s,
                    "sibling_nodes": s in pinned.values(),
                    "sibling_busy": round(busy[s] / dt, 4) if s in busy else None,
                }
            )
        self.noise.append({"tag": self.tag, "other_cpu": round(other, 4), "threads": threads})


def noise_lines(noise: Sequence[Noise]) -> list[str]:
    """the lines that say what HostNoise recorded (its records, a list)"""
    xs = [n["other_cpu"] for n in noise]
    if not xs:
        return []
    worst = max(noise, key=lambda n: n["other_cpu"])
    out = [
        f"== CPU busy outside the node cgroups on the experiment's CPUs (other host users, irq, "
        f"softirq), per run: mean {statistics.mean(xs):.1%}, max {worst['other_cpu']:.1%} ({worst['tag']})"
    ]
    noisy = [n for n in noise if n["other_cpu"] > NOISY]
    if noisy:
        out.append(
            f"   over {NOISY:.0%} (treat with care or rerun): "
            + ", ".join(f"{n['tag']} {n['other_cpu']:.0%}" for n in noisy)
        )
    for n in noise:
        ths = n.get("threads")
        if ths:
            w = max(ths, key=lambda x: x["others"])
            free = [x for x in ths if not x["sibling_nodes"] and x["sibling_busy"] is not None]
            line = (
                f"   {n['tag']}: per thread of our nodes, others up to {w['others']:.1%} (CPU {w['cpu']}: busy "
                f"{w['busy']:.1%}, our nodes {w['nodes']:.1%}, burner {w['burn']:.1%}), mean "
                f"{statistics.mean(x['others'] for x in ths):.1%}"
            )
            if free:
                f = max(free, key=lambda x: x["sibling_busy"])
                line += (
                    f"; their core's other thread, free of nodes, busy up to {f['sibling_busy']:.1%} "
                    f"(CPU {f['sibling']})"
                )
            else:
                line += "; every other thread of their cores holds nodes too"
            out.append(line)
            busy = sorted((x for x in free if x["sibling_busy"] > SIBLING_BUSY), key=lambda x: -x["sibling_busy"])
            if busy:
                out.append(
                    f"   {n['tag']}: over {SIBLING_BUSY:.0%} on the core's other thread of {len(busy)} of "
                    f"{len(ths)} node threads (it slows their CPU work: emulated, their steps may end late, "
                    f"which the report says; else treat with care or rerun): "
                    + ", ".join(f"CPU {x['cpu']} ({x['sibling']} {x['sibling_busy']:.0%})" for x in busy[:8])
                    + (", ..." if len(busy) > 8 else "")
                )
    return out


def log_noise(t: ExperimentTest) -> None:
    """what t's HostNoise recorded, said in t's log and kept in its data"""
    for line in noise_lines(t.noise):
        t.log(line)
    t.data["other_cpu"] = t.noise
