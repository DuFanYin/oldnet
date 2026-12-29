"""What a run takes of this host: that it may run here at all (root, the model's file), the CPUs of its nodes, and its
own.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass

from common.ranges import fmt_list, parse_list
from emulator.host.facts import ccd_and_core_of, limits
from experiments import no_core
from experiments.run.options import Options, refusal
from experiments.run.placement import default_cpus, runner_cpus

ALLOWED = os.sched_getaffinity(0)  # the CPUs this process has as it starts: what its children get back


@dataclass(frozen=True)
class NodeCpus:
    """The hardware threads an emulated run's nodes share, and where that came from"""

    text: str
    why: str

    def cpus(self) -> list[int]:
        return parse_list(self.text)


def check_host(o: Options) -> None:
    """SystemExit with why the run cannot be here"""
    if o.emulate and os.geteuid() != 0:
        raise refusal("--emulate needs root: docker exec -u root oldnet uv run -m experiments.run ...")
    if not o.model.exists():
        raise refusal(f"no model at {o.model}")


def choose_cpus(given: str | None) -> NodeCpus:
    """--cpus, checked to be CPUs this host has; the default unless given"""
    try:
        chosen = (
            NodeCpus(given, "given")
            if given is not None
            else NodeCpus(*default_cpus(ccd_and_core_of(parse_list(limits()[0]))))
        )
        ccd_and_core_of(chosen.cpus())
    except (OSError, ValueError) as e:
        raise refusal(f"--cpus {given}: {e}") from None
    if not chosen.cpus():
        raise refusal("--cpus: no CPUs")
    return chosen


def child_setup() -> None:
    """in a process the run starts, before it execs: no core files (a crash must not leave a 20 GB one), and the CPUs
    the run had before pin_runner(), so that a node's own cgroup alone decides where it runs"""
    no_core()
    os.sched_setaffinity(0, ALLOWED)


def pin_runner(node_cpus: Iterable[int]) -> str:
    """This process (its threads to come; its children get their CPUs back, child_setup()) on the container's CPUs off
    the nodes' cores (placement.runner_cpus()), so that its polling, MemoryWatch and the waits do not run on the nodes'
    threads or beside them, nor count as other users there. The line that says where."""
    try:
        core_of = ccd_and_core_of(sorted(ALLOWED | set(node_cpus)))
    except OSError as e:
        return f"  the run itself: not pinned (the CPUs' topology: {e})"
    mine = runner_cpus(ALLOWED, node_cpus, core_of)
    if not mine:
        return f"  the run itself: not pinned (every CPU of its {fmt_list(ALLOWED)} is on a core of the nodes' threads)"
    os.sched_setaffinity(0, mine)
    return f"  the run itself (polling, MemoryWatch) on CPUs {fmt_list(mine)}: the container's, off the nodes' cores"
