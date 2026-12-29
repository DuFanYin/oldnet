"""Where the time of a request's steps went, of the run's own record: stage by stage, how long a step waited for the
stage before, at its all-reduces, and computed.

  uv run -m experiments.record.steps run.events [--nodes all]
  uv run -m experiments.record.steps runs/runtime/<run>

A decode step is a chain: stage 0 starts from the token of the step before, and each other stage from the stage before
it. Its time on a stage has four parts: from the end of what it starts from until the compute side is asked for the
step; the wait for the handoff's sum; the waits at its own all-reduces, the head's included; and the rest, computing or
waiting for the core. The prompt's steps overlap from stage to stage, so they are averaged for one step on one stage.

On each stage a step goes by the node whose step ended last, of the nodes looked at: --nodes first, each shard's first
node (the one it would be asked of by another shard's first: of the nodes that computed the step there, those whose
home the shard is before those that moved to it, then by number), which are counterparts and ask one another; --nodes
all, every node."""

import argparse
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TextIO

from experiments import record


def first_of_each_shard(run: record.Run, steps: list[record.Step]) -> list[record.Step]:
    """of the Steps of one step of a request, each shard's first node's"""
    first: dict[int, tuple[tuple[bool, int], record.Step]] = {}
    for step in steps:
        order = (run.home_shard(step.node) != step.shard, step.node)
        if step.shard not in first or order < first[step.shard][0]:
            first[step.shard] = (order, step)
    return [step for _, step in first.values()]


def by_stage(run: record.Run, request: record.Request, number: int, nodes: str = "first") -> list[record.Step] | None:
    """The step `number` of a request on each stage: the Step of the node whose step ended last there, of the nodes
    looked at; None when it did not end on every stage."""
    steps = run.steps.get(((request.requester, request.number), number), [])
    if nodes == "first":
        steps = first_of_each_shard(run, steps)
    last: dict[int, record.Step] = {}
    for step in steps:
        stage = run.stage_of(step.shard)
        if stage not in last or step.ended > last[stage].ended:
            last[stage] = step
    return [last[stage] for stage in range(run.stages)] if len(last) == run.stages else None


@dataclass
class Sums:
    """The times of some steps on a stage, added up."""

    steps: int = 0
    before_start: float = 0  # since the end of what it starts from
    handoff_wait: float = 0
    allreduce_wait: float = 0
    allreduces: int = 0
    rest: float = 0

    def add(self, step: record.Step, since: float) -> None:
        waited, count = step.allreduce_waits
        self.steps += 1
        self.before_start += step.started - since
        self.handoff_wait += step.handoff_wait
        self.allreduce_wait += waited
        self.allreduces += count
        self.rest += step.rest

    def each(self) -> tuple[float, ...]:
        """(asked after what it goes on from, the handoff's sum, its all-reduces, how many of them, the rest) a step"""
        n = self.steps
        return (
            self.before_start / n,
            self.handoff_wait / n,
            self.allreduce_wait / n,
            self.allreduces / n,
            self.rest / n,
        )


# a step, s from the step before's end to its own, its Steps by stage, the step before's
type DecodeStep = tuple[int, float, list[record.Step], list[record.Step]]


def decode(run: record.Run, request: record.Request, nodes: str = "first") -> list[DecodeStep]:
    """The request's decode steps that ended on every stage, with the step before: [(step, s from the step before's
    end to its own, the Steps by stage, the step before's)]"""
    found = []
    last = max((step for name, step in run.steps if name == (request.requester, request.number)), default=-1)
    for number in range(run.prompt_steps(request), last + 1):
        steps, before = by_stage(run, request, number, nodes), by_stage(run, request, number - 1, nodes)
        if steps and before:
            found.append((number, steps[-1].ended - before[-1].ended, steps, before))
    return found


def decode_sums(run: record.Run, found: Iterable[DecodeStep]) -> Sums:
    """the Sums of those decode steps over all stages: divided by the steps, what one step spends through the
    stages"""
    sums = Sums()
    for _, _, steps, before in found:
        for stage, step in enumerate(steps):
            sums.add(step, steps[stage - 1].ended if stage else before[-1].ended)
    return sums


def prompt_sums(
    run: record.Run, request: record.Request, nodes: str = "first", stage: int | None = None, after_first: bool = False
) -> Sums:
    """the Sums of the prompt's steps, on one stage or on all; after_first: without the first step, which does not
    wait for one before it on its own stage. A step starts from the stage before and from the step before on its
    own stage: the later counts."""
    sums = Sums()
    for number in range(1 if after_first else 0, run.prompt_steps(request)):
        steps, before = by_stage(run, request, number, nodes), by_stage(run, request, number - 1, nodes)
        if not steps or (after_first and not before):
            continue
        for at, step in enumerate(steps):
            if stage is not None and at != stage:
                continue
            stage_before = steps[at - 1].ended if at else (0 if after_first else request.asked)
            sums.add(step, max(stage_before, before[at].ended if before else 0))
    return sums


def print_request(run: record.Run, request: record.Request, nodes: str, out: TextIO) -> None:
    name = f"request {request.number} of requester {request.requester}"
    found = decode(run, request, nodes)
    if found:
        sums = decode_sums(run, found)
        steps = len(found)
        print(
            f"steps: {name}, a decode step on average of {steps}: {sum(took for _, took, _, _ in found) / steps:.3f} "
            f"s from the step before's end to its own, through {run.stages} stages; from one stage's end to the "
            f"next's step asked {sums.before_start / steps:.3f} s; waiting for the handoff's sum "
            f"{sums.handoff_wait / steps:.3f} s; at its own all-reduces {sums.allreduce_wait / steps:.3f} s "
            f"({sums.allreduces / steps:.0f} of them); the rest of its steps, computing or waiting for the core, "
            f"{sums.rest / steps:.3f} s",
            file=out,
        )
        print(
            f"steps: {name}, each decode step, s from the step before's end to its own:"
            + "".join(f" {number}:{took:.2f}" for number, took, _, _ in found),
            file=out,
        )
        longest = max(found, key=lambda x: x[1])[0]
        for number, _, steps_by_stage, before in found:  # with the steps beside it: they show where a wait began
            if abs(number - longest) > 1:
                continue
            stages = ""
            for stage, step in enumerate(steps_by_stage):
                since = steps_by_stage[stage - 1].ended if stage else before[-1].ended
                stages += (
                    f"; stage {stage}: node {step.node} asked {step.started - since:.3f} s after what it goes "
                    f"on from, at {step.started:.3f}, the handoff's sum {step.handoff_wait:.3f}, its "
                    f"all-reduces {step.allreduce_waits[0]:.3f}, the rest {step.rest:.3f}, ended at "
                    f"{step.ended:.3f}"
                )
            print(f"steps: {name}, step {number}{' (the longest)' if number == longest else ''}{stages}", file=out)
    prompt = run.prompt_steps(request)
    first, last = by_stage(run, request, 0, nodes), by_stage(run, request, prompt - 1, nodes)
    sums = prompt_sums(run, request, nodes)
    if first and last and sums.steps:
        asked, handoff, allreduce, count, rest = sums.each()
        print(
            f"steps: {name}, the prompt's {prompt} steps: the first leaves the last stage "
            f"{first[-1].ended - request.asked:.3f} s after the request began, the last "
            f"{last[-1].ended - request.asked:.3f} s; a step on a stage on average: asked {asked:.3f} s after what "
            f"it goes on from (the stage before's step, or its own stage's step before, the later); waiting for "
            f"the handoff's sum {handoff:.3f} s; at its own all-reduces {allreduce:.3f} s ({count:.1f} of them); "
            f"the rest {rest:.3f} s",
            file=out,
        )
    each = ""
    for number in range(prompt):
        if ended := by_stage(run, request, number, nodes):
            each += f" {number}:{ended[0].ended:.2f}/{ended[-1].ended:.2f}"
    if each:
        print(
            f"steps: {name}, each of the prompt's steps, s when it ends on the first stage / on the last:{each}",
            file=out,
        )
    stages = ""
    for stage in range(run.stages):  # a pipeline goes at the pace of its slowest stage
        sums = prompt_sums(run, request, nodes, stage, after_first=True)
        if sums.steps:
            asked, handoff, allreduce, _, rest = sums.each()
            stages += f"; {stage}: {asked:.3f} + {handoff:.3f} + {allreduce:.3f} + {rest:.3f}"
    if stages:
        print(
            f"steps: {name}, the prompt's steps after the first on each stage, s on average (asked after what it "
            f"goes on from + waiting for the handoff's sum + at its all-reduces + the rest){stages}",
            file=out,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file a process of the run wrote, or a real run's directory")
    parser.add_argument(
        "--nodes",
        choices=("first", "all"),
        default="first",
        help="the nodes a stage's step goes by: each shard's first node, or all",
    )
    args = parser.parse_args()
    run = record.read(*args.outputs)
    for request in run.requests.values():
        print_request(run, request, args.nodes, sys.stdout)


if __name__ == "__main__":
    main()
