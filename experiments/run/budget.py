"""A run's budget (planning/budget.h), asked of model-info with the run's own plan before anything starts: a plan that
it refuses is not run."""

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

from common.budget import figures_of, said_of, stage_bytes_of
from common.record import give_back
from experiments.run import MIB, PROG
from experiments.run.host import child_setup
from experiments.run.options import Options, refusal
from experiments.run.plan_file import nominal_memory, plan_lines, write_plan


def logged_of(text: str) -> float:
    """the most a token of a request takes of a node's storage, in its logs, MiB"""
    return figures_of(text)["logs_token_bytes"] / MIB


def release_timeout_s(text: str) -> float:
    """the device's seconds from a request's end, or the last fault's, in which every node lets go of it, as the
    simulation has it (simulator/run/run.cpp): two failure timeouts and four polls (the nodes tell each other; one
    stopped or cut off, once it is reached again)"""
    figures = figures_of(text)
    return (2 * figures["F_ms"] + 4 * figures["T_ms"]) / 1e3


def stored_of(tokens: int, text: str) -> float:
    """what an emulated node's storage comes to hold at the most, MiB: by the plan's budget, the logs of requests of so
    many tokens in all and, if the group takes snapshots, what bounds those of a request of so many"""
    figures = figures_of(text)
    snapshots = figures.get("snapshots_fixed_bytes", 0) + tokens * figures.get("snapshots_token_bytes", 0)
    return tokens * logged_of(text) + snapshots / MIB


def storage_each(tokens: int, text: str) -> int:
    """an emulated node's storage, MiB: what it comes to hold (stored_of) and its logs once more; 8 MiB at least (its
    stores, tables and marks are a few KiB)"""
    return max(8, math.ceil(stored_of(tokens, text) + tokens * logged_of(text)))


@dataclass(frozen=True)
class RunBudget:
    """The budget of a run's plan. text: all that model-info says of it (budget.txt). memory: a node's of the nominal
    device, MiB (None: not said). says: the lines that the budget adds to the plan (its lines "plan: ..."), such as a
    failure timeout longer than the default; a node refuses a plan that says otherwise. splits: what of a layer the
    layout splits, as model-check --splits takes it"""

    text: str
    memory: float | None
    says: tuple[str, ...]
    splits: str


def ask_budget(
    o: Options, d: Path, memory: float | None, says: tuple[str, ...] = ()
) -> subprocess.CompletedProcess[str]:
    plan = write_plan(plan_lines(o, d, memory, says), d / "budget-plan.txt")
    try:
        return subprocess.run(
            [str(o.bin / "model-info"), "--budget", str(plan)], capture_output=True, text=True, preexec_fn=child_setup
        )
    finally:
        plan.unlink()


def budget_failure(r: subprocess.CompletedProcess[str]) -> SystemExit:
    return refusal(f"model-info --budget failed:\n{(r.stdout + r.stderr)[-3000:]}")


def fitting_memory(o: Options, d: Path) -> float:
    """--node-mem fits: the least memory, to 0.01 MiB, the plan's heaviest node fits: by the budget with no memory said.
    What else that budget is refused for (its sockets) is check_budget()'s to say"""
    r = ask_budget(o, d, None)
    peaks = [stage["peak"] for stage in stage_bytes_of(r.stdout)]
    if not peaks:
        raise budget_failure(r)
    return math.ceil(max(peaks) / MIB * 100) / 100


def check_budget(o: Options, d: Path) -> RunBudget:
    """The budget of the run's plan, also in d/budget.txt; SystemExit with why when it refuses the plan (its line
    "refused: ..")"""
    memory = nominal_memory(o)
    if o.node_mem_fits:
        memory = fitting_memory(o, d)
        print(f"{PROG}: --node-mem fits: {memory:.2f} MiB", flush=True)
    r = ask_budget(o, d, memory)
    says = tuple(said_of(r.stdout, "plan"))
    if says:
        r = ask_budget(o, d, memory, says)
        if tuple(said_of(r.stdout, "plan")) != says:
            raise refusal(
                f"the budget of the plan that says what its budget takes ({'; '.join(says)}) takes other:\n{r.stdout}"
            )
    path = d / "budget.txt"
    path.write_text(r.stdout + r.stderr)
    give_back(path)
    if why := said_of(r.stdout, "refused"):
        raise refusal(f"the plan is refused by its budget ({why[0]}) before anything started ({path}):\n{r.stdout}")
    if r.returncode:
        raise budget_failure(r)
    splits = said_of(r.stdout, "splits")
    if len(splits) != 1:
        raise refusal(f"model-info --budget said no splits ({path})")
    return RunBudget(r.stdout, memory, says, splits[0])
