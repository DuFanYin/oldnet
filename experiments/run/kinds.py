"""The kinds of device a run's nodes are besides the one --emulate names, the nominal one: what --kind says of each,
and its lines of the run's plan (runtime/run_plan.h: `device <name> <one of a device's lines>`, and its name at the end
of its nodes' lines)."""
import re
from dataclasses import dataclass

from emulator.host import fmt_list, parse_list

# What a kind has other than the nominal device, as the simulation's --kind says it (simulator/run/options.cpp): its
# memory's bandwidth, GB/s; the memory a node has, MiB; its storage's MB/s, ms an access and GB. And slow, here alone:
# how many times slower its CPU, its memory and its core all are
LINES = {"mem-mb": "memory", "storage-mbs": "storage_mbs", "storage-ms": "storage_ms", "storage-gb": "storage_gb"}
WHAT = ("slow", "mem-gbs", *LINES)
ZERO = ("storage-mbs", "storage-ms", "storage-gb")      # those that may be 0: no limit, no wait, not said


@dataclass(frozen=True)
class Kind:
    name: str
    nodes: tuple    # which are of it
    has: dict       # {one of WHAT: how much}

    def __str__(self):
        return f"{self.name}, nodes {fmt_list(self.nodes)}: " + ", ".join(f"{k} {v:g}" for k, v in self.has.items())


def parse(said, N):
    """The kinds --kind says, each NAME:NODES:WHAT=VALUE[,WHAT=VALUE..], of a run of N nodes; ValueError, with what is
    wrong"""
    kinds, taken = [], {}
    for text in said:
        name, _, rest = text.partition(":")
        which, _, values = rest.partition(":")
        try:
            nodes = tuple(sorted(set(parse_list(which))))
            has = {k: float(v) for k, _, v in (x.partition("=") for x in values.split(","))}
        except ValueError:
            raise ValueError(f"{text}: NAME:NODES:WHAT=VALUE[,WHAT=VALUE..]") from None
        if not re.fullmatch(r"[A-Za-z][\w-]*", name) or name == "nominal" or any(k.name == name for k in kinds):
            raise ValueError(f"{text}: a name of its own, one word (nominal is the device's that --emulate names)")
        if not nodes or nodes[-1] >= N:
            raise ValueError(f"{text}: nodes 0 to {N - 1}")
        if unknown := [k for k in has if k not in WHAT]:
            raise ValueError(f"{text}: {', '.join(unknown)}: not one of {', '.join(WHAT)}")
        if bad := [k for k, v in has.items() if not (0 < v < 1e9 or v == 0 and k in ZERO)]:
            raise ValueError(f"{text}: {', '.join(bad)}: more than 0")
        if twice := [i for i in nodes if i in taken]:
            raise ValueError(f"{text}: node {twice[0]} is of {taken[twice[0]]} already")
        taken |= dict.fromkeys(nodes, name)
        kinds.append(Kind(name, nodes, has))
    return kinds


def of_node(kinds, i):
    """node i's kind; None: the nominal device"""
    return next((k for k in kinds if i in k.nodes), None)


def cpu_lines(kind, device):
    """what a kind's CPU and memory's bandwidth are, as lines of a device's: the nominal device's (its lines by first
    word, common.device), slow times slower. A pad is what a node adds to a ns of its host thread's: the host's clock
    over the device's, less the host's own"""
    slow, gbs = kind.has.get("slow", 1), kind.has.get("mem-gbs")
    if slow == 1 and gbs is None:
        return []
    ops, sw, nominal = map(float, device["pad"].split()[1:])
    lines = ["pad " + " ".join(f"{x:g}" for x in (*(max(0, (1 + x) * slow - 1) for x in (ops, sw)),
                                                gbs or nominal / slow))]
    if "core" in device and slow != 1:
        *costs, message = device["core"].split()[1:]
        lines.append(" ".join(["core", *(str(round(int(c) * slow)) for c in costs), message]))
    return lines


def plan_lines(kinds, device, memory=True):
    """the kinds' lines of a run's plan, where the nominal device's are these; memory False: no node's memory said"""
    return [f"device {k.name} {line}" for k in kinds for line in cpu_lines(k, device) +
            [f"{LINES[what]} {v:g}" for what, v in k.has.items() if what in LINES and (memory or what != "mem-mb")]]
