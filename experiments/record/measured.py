"""The numbers that the formulas are held against, each read of one or two runs' own records.

  uv run -m experiments.record.measured <dir>      a line a number, "key value  # what", of the runs that are there

<dir> holds the runs of the target layout by name: <name>/<name>.events, or <name>, a real run's directory. NUMBERS says
which number is read of which run. A number whose run is not there is said to be missing.

  quiet-320-loss0, quiet-640-loss0, quiet-1600-loss0     nothing lost, no fault, a prompt of 18 tokens
  first-8 .. first-256                                   ... 320 nodes, a prompt of so many
  off-all                                                320 nodes, every optimization off
  k2-quiet-short, k2-kill25-short                        640 nodes on the device's link: no fault; 160 destroyed
  long-640                                               ... a request of many epochs, shards vacated on its way"""

import argparse
import math
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from itertools import pairwise
from pathlib import Path

from experiments import record
from experiments.record import steps
from experiments.record.table import row

type Numbers = tuple[float, ...]


def first_request(run: record.Run) -> record.Request:
    return next(iter(run.requests.values()))


def steps_of(run: record.Run, number: int) -> list[record.Step]:
    """the first request's step `number`, as each node that made it did"""
    request = first_request(run)
    return run.steps.get(((request.requester, request.number), number), [])


def own_wait_s(step: record.Step) -> float:
    """at its stage's own all-reduces, the head's not among them"""
    return step.allreduce_waits[0] - sum(
        until - since for at, since, until in step.waits if at == record.HEAD_ALLREDUCE
    )


# ---- a token, and a prompt


def token_s(run: record.Run) -> Numbers:
    """a decode token, the median of those before a fault"""
    return (float(row(run)["token"]),)


def first_token_s(run: record.Run) -> Numbers:
    """from the requester's first word to the first token"""
    return (float(row(run)["first"]),)


def chunk_s(run: record.Run) -> Numbers:
    """each chunk more of a prompt, the pipeline full: from the last stage's end of the first to its end of the last
    chunk before the one that makes the token"""
    request = first_request(run)
    last = run.prompt_steps(request) - 2
    ended = [steps.by_stage(run, request, number) for number in (0, last)]
    if last < 1 or not ended[0] or not ended[1]:
        raise ValueError(f"a prompt of {request.prompt} tokens has no chunks one behind the other")
    return ((ended[1][-1].ended - ended[0][-1].ended) / last,)


def first_chunk_parts_ms(run: record.Run) -> Numbers:
    """the prompt's first step on a stage after the first, on average: from the stage before's end to the handoff's sum;
    at its own all-reduces; computing or waiting for the core"""
    by_stage = steps.by_stage(run, first_request(run), 0)
    if not by_stage:
        raise ValueError("the first step did not end on every stage")
    parts = [
        (step.started - before.ended + step.handoff_wait, step.allreduce_waits[0], step.rest)
        for before, step in pairwise(by_stage)
    ]
    return tuple(statistics.mean(part) * 1e3 for part in zip(*parts, strict=True))


# ---- a node that has more to do than with a node a shard


def giving_others_ms(many: record.Run, alone: record.Run) -> Numbers:
    """The prompt's first step, with several nodes a shard against one: how much longer the first node of a shard
    computes or waits for the core, and how much longer it waits at the handoff and at its stage's own all-reduces, on
    the middle stage where the most of that is, its median node. That is a stage whose nodes all give the others of
    their shards the step's input as they make the step; on the other stages few of them do."""

    def by_shard(run: record.Run) -> dict[int, record.Step]:
        return {step.shard: step for step in steps.first_of_each_shard(run, steps_of(run, 0))}

    first, quiet = by_shard(many), by_shard(alone)
    of_stage = []
    for stage in range(1, many.stages - 1):
        shards = [shard for shard in first if many.stage_of(shard) == stage and shard in quiet]
        rest = statistics.median(first[shard].rest - quiet[shard].rest for shard in shards)
        waits = statistics.median(
            first[shard].handoff_wait + own_wait_s(first[shard]) - quiet[shard].handoff_wait - own_wait_s(quiet[shard])
            for shard in shards
        )
        of_stage.append((rest * 1e3, waits * 1e3))
    return max(of_stage, key=sum)


def alone_on_its_shard_ms(destroyed: record.Run, quiet: record.Run) -> Numbers:
    """A share of the nodes destroyed and every shard filled again: how much longer a node that is alone on its shard
    computes or waits for the core in a decode step than the shard's soonest node with nobody gone, on average over the
    middle stages and the steps from the second token after the last weights were in."""
    fault = destroyed.first_fault()
    if fault is None:
        raise ValueError("no node was destroyed")
    ready = max((time for time, _, _ in destroyed.ready if time > fault), default=fault)
    settled = [time for time in first_request(destroyed).tokens if time > ready][1]
    more = []
    for (name, number), made in destroyed.steps.items():
        if name is None or min(step.started for step in made) < settled:
            continue
        soonest: dict[int, record.Step] = {}
        for step in steps_of(quiet, number):
            if step.shard not in soonest or step.ended < soonest[step.shard].ended:
                soonest[step.shard] = step
        on: defaultdict[int, list[record.Step]] = defaultdict(list)
        for step in made:
            on[step.shard].append(step)
        more += [
            there[0].rest - soonest[shard].rest
            for shard, there in on.items()
            if len(there) == 1 and shard in soonest and 0 < destroyed.stage_of(shard) < destroyed.stages - 1
        ]
    if not more:
        raise ValueError("the run with nobody gone has none of the steps after the shards were filled")
    return (statistics.mean(more) * 1e3,)


# ---- a long request

SNAPSHOT_EVERY = 128  # steps: Settings::snapshot_every, where a run's command gives no other
WITHIN = 32  # steps: the upkeep of an epoch's snapshots is over by then


def snapshot_every(run: record.Run) -> int:
    """how many steps apart the run's snapshots are (0: it takes none)"""
    given = re.findall(r"--set snapshot_every=(\d+)", run.run.get("command", ""))
    return int(given[-1]) if given else SNAPSHOT_EVERY


def boundaries_s(run: record.Run) -> Iterator[tuple[int, float]]:
    """What the upkeep of each epoch's snapshots adds to the tokens it goes beside: (the positions of the snapshots, s),
    the WITHIN steps after the epoch's last against the epoch's own decode steps but its first WITHIN, on average. Not
    where a fault falls among those."""
    every, request = snapshot_every(run), first_request(run)
    prompt = run.prompt_steps(request)
    made = {number: (took, by_stage[-1].ended) for number, took, by_stage, _ in steps.decode(run, request)}
    faults = [time for time, kind, _ in run.faults if kind in record.FAULTS]
    for last in range(every - 1, max(made, default=0) - WITHIN + 1, every) if every else ():
        # (the first step after the prompt goes beside what is left of it)
        own = range(max(prompt + 1, last - every + 1 + WITHIN), last + 1)
        beside = range(last + 1, last + 1 + WITHIN)
        if not own or not all(number in made for number in (*own, *beside)):
            continue
        if any(made[own[0]][1] < time < made[beside[-1]][1] for time in faults):
            continue
        usual = statistics.mean(made[number][0] for number in own)
        yield last + 1 + request.prompt - prompt, sum(made[number][0] - usual for number in beside)


def first_boundary_s(run: record.Run) -> Numbers:
    """(the positions of the first epoch's snapshots that can be read, what their upkeep adds, s)"""
    found = next(boundaries_s(run), None)
    if found is None:
        raise ValueError("no snapshot was taken with enough steps on both sides of it and no fault")
    return found


def replayed_step_ms(run: record.Run) -> Numbers:
    """A decode step replayed of the log, by a node come to a shard that was vacated: (the mean of the stages, the least
    of them, the most), over the steps that such a node made with no all-reduce of its stage."""
    fault = run.first_fault()
    came = {node for time, node, _, _ in run.moves if fault is not None and time >= fault}
    prompt = run.prompt_steps(first_request(run))
    on_stage: defaultdict[int, list[float]] = defaultdict(list)
    for (_, number), made in run.steps.items():
        for step in made:
            if step.node in came and number >= prompt and not step.allreduce_waits[1]:
                on_stage[run.stage_of(step.shard)].append(step.ended - step.started)
    if not on_stage:
        raise ValueError("no node replayed a decode step")
    each = [statistics.mean(took) * 1e3 for took in on_stage.values()]
    return statistics.mean(each), min(each), max(each)


# ---- what a node sends, works, holds


def last_counts(run: record.Run, kind: str) -> list[record.Values]:
    """each node's last counts of a kind"""
    return [values for said in run.counts.values() if (values := {k: v for _, k, v in said}.get(f"counts {kind}"))]


def datagrams_in_s(run: record.Run) -> Numbers:
    """the datagrams a node takes in a second as the request decodes: (on average, the most)"""
    tokens = first_request(run).tokens
    each = []
    for said in run.counts.values():
        found = [(time, v["datagrams_in"]) for time, kind, v in said if kind == "counts protocol"]
        found = [(time, count) for time, count in found if tokens[0] <= time <= tokens[-1]]
        if len(found) > 1:
            each.append((found[-1][1] - found[0][1]) / (found[-1][0] - found[0][0]))
    return statistics.mean(each), max(each)


def core_share(run: record.Run) -> Numbers:
    """the core's part that the protocol and the kernel take over the run, %: (on average, the most)"""
    end = run.ended if run.ended == run.ended else math.inf
    each = [100 * v["core_charged_ns"] / 1e9 / end for v in last_counts(run, "core")]
    return statistics.mean(each), max(each)


def sent_mb(run: record.Run) -> Numbers:
    """what a node sends, IP's and UDP's header with each datagram, MB: (on average, the most)"""
    headers = 48
    each = [(v["bytes_out"] + headers * v["datagrams_out"]) / 1e6 for v in last_counts(run, "protocol")]
    return statistics.mean(each), max(each)


def stored_gb(run: record.Run) -> Numbers:
    """what the node whose storage holds the most of each holds, GB: weights, tables, log, snapshots"""
    said = [values for counts in run.counts.values() for _, kind, values in counts if kind == "counts storage"]
    kinds = ("weights", "tables", "log", "snapshots")
    return tuple(max(values.get(f"stored_{kind}_bytes", 0) for values in said) / 1e9 for kind in kinds)


type Reading = tuple[str, Callable[..., Numbers], tuple[str, ...]]  # a number's key, how it is read, of which runs

PROMPTS = (8, 16, 64, 256)
NUMBERS: tuple[Reading, ...] = (
    ("token_320_loss0_s", token_s, ("quiet-320-loss0",)),
    ("token_640_loss0_s", token_s, ("quiet-640-loss0",)),
    ("token_640_s", token_s, ("k2-quiet-short",)),
    ("token_off_all_s", token_s, ("off-all",)),
    ("first_token_18_s", first_token_s, ("quiet-320-loss0",)),
    *((f"first_token_{prompt}_s", first_token_s, (f"first-{prompt}",)) for prompt in PROMPTS),
    ("chunk_s", chunk_s, ("first-256",)),
    ("first_chunk_parts_ms", first_chunk_parts_ms, ("quiet-320-loss0",)),
    ("giving_others_ms", giving_others_ms, ("quiet-1600-loss0", "quiet-320-loss0")),
    ("alone_on_its_shard_ms", alone_on_its_shard_ms, ("k2-kill25-short", "k2-quiet-short")),
    ("first_boundary_positions_s", first_boundary_s, ("long-640",)),
    ("replayed_step_ms", replayed_step_ms, ("long-640",)),
    ("datagrams_in_s", datagrams_in_s, ("quiet-320-loss0",)),
    ("core_share_640", core_share, ("k2-quiet-short",)),
    ("sent_640_mb", sent_mb, ("k2-quiet-short",)),
    ("stored_640_gb", stored_gb, ("k2-quiet-short",)),
)


def output_of(directory: Path, name: str) -> Path | None:
    """where a run's record is (None: it is not there)"""
    events = directory / name / f"{name}.events"
    if events.exists():
        return events
    return directory / name if record.outputs(directory / name) and (directory / name).is_dir() else None


def read_numbers(directory: Path, readings: Sequence[Reading] = NUMBERS) -> Iterator[str]:
    """a line a number"""
    runs: dict[str, record.Run] = {}
    for key, read, names in readings:
        found = {name: output_of(directory, name) for name in names}
        missing = [name for name, path in found.items() if path is None]
        if missing:
            yield f"# {key}: no {', '.join(missing)}"
            continue
        for name, path in found.items():
            if name not in runs and path:
                runs[name] = record.read(path)
        try:
            values = read(*(runs[name] for name in names))
        except ValueError as error:
            yield f"# {key}: {error}"
            continue
        what = " ".join((read.__doc__ or "").split())
        yield f"{key} {','.join(f'{value:.3f}' for value in values)}  # {'; '.join(names)}: {what}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path, help="the runs' directory")
    args = parser.parse_args()
    for said in read_numbers(args.directory):
        print(said)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
