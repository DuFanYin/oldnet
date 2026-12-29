"""The plan file of a run: what every process reads as it starts (runtime/run_plan.h), a fact a line. The budget and the
calibration are asked of the same lines before the run has its places."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from experiments.run import BASE_PORT, kinds
from experiments.run.device import cpu_lines
from experiments.run.options import Options


class Places(Protocol):
    """Where the processes are, and what a node's CPU costs there (launchers.py)"""

    pad: list[str]  # the lines of the nominal device's CPU, and the ops' costs
    device: dict[str, str]  # the nominal device's lines, at the frequency those were measured at

    def ip(self, i: int) -> str: ...


def nominal_memory(o: Options) -> float | None:
    """the memory of a node of the nominal device, MiB; None: not said, and nothing refused for it (on the host)"""
    return o.node_mem or (float(o.device["memory"].split()[1]) if o.emulate else None)


def node_memory(o: Options, nominal: float, i: int) -> float:
    """node i's memory, MiB: its kind's own, or the nominal device's"""
    kind = kinds.of_node(o.kinds, i)
    return kind.has.get("mem-mb", nominal) if kind else nominal


def plan_lines(
    o: Options, d: Path, memory: float | None, says: Sequence[str] = (), places: Places | None = None, log_t0: int = 0
) -> list[str]:
    """The plan's lines. memory: the nominal device's, MiB (None: not said). says: what the budget takes of the plan
    (budget.py), which comes after --set's. places None: a plan for its budget or the calibration alone, with made-up
    addresses and the device's CPU at the frequency that its core's costs in device/spec.h are for. log_t0
    (CLOCK_MONOTONIC ns): what every process's log times are since; 0 of a plan that no process runs by"""
    lines = [
        f"model {o.model}",
        f"dir {d}",
        f"layout {o.stages} {o.P} {o.N}",
        f"shards_per_node {o.shards_per_node}",
        f"threads {o.threads}",
        f"storage_mbs {o.storage_mbs:g}",
        f"storage_ms {o.storage_ms:g}",
        f"set chunk_len {o.chunk_len}",
        f"log_t0 {log_t0}",
        f"graph_cap {o.graph_cap}",
        o.device["socket_max"],
        o.device["storage_gb"],
        f"link_up_mbit {o.link.up_mbit:g}",
        f"link_down_mbit {o.link.down_mbit:g}",
        f"link_delay_ms {o.link.delay_ms if o.emulate else 0:g}",  # on the host, none
        f"link_jitter_ms {o.link.jitter_ms if o.emulate else 0:g}",
        f"link_loss {float(o.link.loss.rstrip('%')) / 100 if o.emulate else 0:g}",
    ]
    if o.division:
        lines.append(f"division {o.division}")
    if log_t0 and o.dilation != 1:
        lines.append(f"dilation {o.dilation:g}")
    if memory:
        lines.append(f"memory {memory:.2f}".rstrip("0").rstrip("."))
    lines += places.pad if places else cpu_lines(o.device)
    lines += kinds.plan_lines(o.kinds, places.device if places else o.device)
    lines += [f"set {s.replace('=', ' ', 1)}" for s in o.settings]
    lines += says
    named = {i: f" {k.name}" for k in o.kinds for i in k.nodes}
    lines += [
        f"node {i} {places.ip(i) if places else '127.0.0.1'} {BASE_PORT + i}{named.get(i, '')}" for i in range(o.N)
    ]
    return lines


def write_plan(lines: Sequence[str], path: Path) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path
