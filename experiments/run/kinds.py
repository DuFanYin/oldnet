"""The kinds of device a run's nodes are besides the one --emulate names, the nominal one: what --kind says of each,
and its lines of the run's plan (runtime/run_plan.h: `device <name> <one of a device's lines>`, and its name at the end
of its nodes' lines)."""
from collections.abc import Sequence
from dataclasses import dataclass

from common.device import parse_kinds
from common.ranges import fmt_list

# What --kind says of a kind (device/kinds.h, which checks it) that is a line of a device's in the plan as it is. The
# rest, its memory's bandwidth (mem-gbs) and how many times slower its CPU, its memory and its core all are (slow), are
# said against the nominal device's (cpu_lines)
LINES = {"mem-mb": "memory", "storage-mbs": "storage_mbs", "storage-ms": "storage_ms", "storage-gb": "storage_gb"}


@dataclass(frozen=True)
class Kind:
    name: str
    nodes: tuple[int, ...]      # which are of it
    has: dict[str, float]       # {what it has other than the nominal device, as --kind says it: how much}

    def __str__(self) -> str:
        return f"{self.name}, nodes {fmt_list(self.nodes)}: " + ", ".join(f"{k} {v:g}" for k, v in self.has.items())


def parse(given: Sequence[str], N: int) -> list[Kind]:
    """The kinds --kind says, each NAME:NODES:WHAT=VALUE[,WHAT=VALUE..], of a run of N nodes; ValueError, with what is
    wrong"""
    return [Kind(*k) for k in parse_kinds(given, N)]


def of_node(kinds: Sequence[Kind], i: int) -> Kind | None:
    """node i's kind; None: the nominal device"""
    return next((k for k in kinds if i in k.nodes), None)


def cpu_lines(kind: Kind, device: dict[str, str]) -> list[str]:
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


def plan_lines(kinds: Sequence[Kind], device: dict[str, str]) -> list[str]:
    """the kinds' lines of a run's plan, where the nominal device's are these"""
    return [f"device {k.name} {line}" for k in kinds for line in
            [*cpu_lines(k, device), *(f"{LINES[what]} {v:g}" for what, v in k.has.items() if what in LINES)]]
