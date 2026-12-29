"""What the device's costs are on this host, measured once for a run before any of its nodes starts."""

import functools
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from common.ranges import fmt_list
from common.record import ExperimentRecord
from emulator.host.facts import busy_shares, proc_stat, sibling
from emulator.measure.noise import SIBLING_BUSY
from experiments import no_core
from experiments.run.options import refusal
from experiments.run.placement import calibration_core
from experiments.run.plan_file import write_plan


@dataclass(frozen=True)
class Costs:
    """ghz: the frequency the core they were measured on ran at. lines: the plan's, products, product, ops, op, and
    calibrated, which says where and at what frequency they were made"""

    ghz: float
    lines: tuple[str, ...]


def calibrate(
    program: Path, cpus: Sequence[int], d: Path, rec: ExperimentRecord, plan: Sequence[str], tries: int = 30
) -> Costs:
    """The costs of the products (MatmulCosts) and of the other ops (OpCosts) for the plan (its lines without the nodes'
    places), measured by `program` for every node alike. It runs on one of the nodes' cores (cpus) whose two threads
    were quiet the second before (calibration_core(), noise.SIBLING_BUSY) and stayed so meanwhile: so call it before the
    nodes and the emulator's burners start. SystemExit after so many tries."""
    path = write_plan(plan, d / "calibrate-plan.txt")
    cmd = [str(program), "--plan", str(path)]
    try:
        sib = {c: sibling(c) for c in cpus}

        def beside(busy: Mapping[int, float], c: int) -> float:
            """how busy the other thread of c's core was (0: it has none)"""
            other = sib[c]
            return 0 if other is None else busy.get(other, 0)

        seen = ""
        for _ in range(tries):
            before = busy_for_a_second()
            c = calibration_core(cpus, before, sib, SIBLING_BUSY)
            if c is None:
                quietest = sorted(cpus, key=lambda x: max(before.get(x, 0), beside(before, x)))[:3]
                seen = (
                    f"no core of the nodes' {fmt_list(cpus)} with both threads under {SIBLING_BUSY:.0%} busy (the "
                    f"quietest: "
                    + ", ".join(f"{x} {before.get(x, 0):.0%} and {sib[x]} {beside(before, x):.0%}" for x in quietest)
                    + ")"
                )
                continue
            t0 = proc_stat()
            p = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=functools.partial(run_on, c))
            during = beside(busy_shares(t0, proc_stat()), c)
            if p.returncode != 0:
                raise refusal(f"the device's costs: {' '.join(cmd)}: exit {p.returncode}\n{p.stderr}")
            if during > SIBLING_BUSY:
                seen = f"CPU {c}'s other thread CPU {sib[c]} {during:.0%} busy while they were measured"
                continue
            ghz, table = core_ghz_of(p.stdout)
            made = (
                f"calibrated on CPU {c} (its core's other thread CPU {sib[c]}: {beside(before, c):.0%} busy "
                f"the second before, {during:.0%} meanwhile), at {ghz:.2f} GHz"
            )
            for line in p.stderr.splitlines():
                if line.startswith(("products of", "ops of")):  # what calibrate measured, of each table
                    rec.log(f"  the device's costs, for every node: {made}; {line[:200]}...")
            return Costs(ghz, (*table, made))
        raise refusal(f"the device's costs not measured in {tries} tries: {seen}")
    finally:
        path.unlink()


def busy_for_a_second() -> dict[int, float]:
    before = proc_stat()
    time.sleep(1)
    return busy_shares(before, proc_stat())


def run_on(cpu: int) -> None:
    """in a process about to exec calibrate"""
    no_core()
    os.sched_setaffinity(0, {cpu})


def core_ghz_of(said: str) -> tuple[float, list[str]]:
    """(the frequency, GHz; the plan's lines) of what calibrate said on stdout: the frequency is its last line"""
    *table, last = [line for line in said.splitlines() if line.strip()]
    key, ghz = last.split()
    if key != "clock":
        raise ValueError(f"calibrate's last line is not its clock: {last}")
    return float(ghz), table
