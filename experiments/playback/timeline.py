"""A run's timeline for the page (timeline.md), of the run's own output: the events its processes wrote (common/line.h),
those of one output or of several put in the order of their times, an event a line, each a JSON object.

  simulate $ARGS --events run.events && uv run -m experiments.playback.timeline run.events > run.timeline
  uv run -m experiments.playback.timeline runs/runtime/<run> --model weights/<first file>.gguf > run.timeline

An output is as experiments.record reads it: a file a process wrote, or a real run's directory. The timeline goes to
stdout. It has every event but those the page does not draw (NOT_FOR_THE_PAGE).
Its first line is the run (the event `run`, which whoever ran the experiment wrote), with what the events come to
(`scene`; `recoveries` and their `stalls`: experiments.record.recoveries), the all-reduces that are not a stage's own,
and what only the one who makes the timeline knows: --title, --version, and the request's text: --said, a file of
experiments.playback.request_text's for a prompt as long as the run's; or, of a real run's directory, --model, the
model's file, by whose vocabulary the run's own prompt and reference are turned into text. experiments.playback.site
makes the timelines of many runs at once.

Whether the run passed is not asked here: experiments.record.verdict says."""

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from common import line
from experiments import playback, record
from experiments.playback.request_text import text_of
from experiments.record.recoveries import Recovery, recoveries
from experiments.record.verdict import limits

# the events that the page does not draw: a core's, which computes for a millisecond at a time; and what the run says
# of itself for whoever judges it (experiments/record)
NOT_FOR_THE_PAGE = ("core", "expected", "bound", "problem", "part", "unjudged")

# What whoever runs the experiment does to a run besides destroying nodes, as the page's choices name it and in their
# order: the simulator's kinds of fault (simulator/cluster/faults.h), and `requester`, anything done to a requester.
BLOW_S = 0.5  # processes that end within so long of a blow's first are of that blow
FAULTS = ("restart", "wipe", "stop", "freeze", "cut", "oneway", "unread", "corrupt", "hang", "forget", "requester")


def fault_of(event: dict[str, Any]) -> str | None:
    """the fault that an event says was done to the run, one of FAULTS; None: it says none (a node's process ended,
    which is the scene "destroyed"; or a fault is over, as `cont` and `heal` say)"""
    kind = event["e"]
    if kind in ("off", "stop") and "node" not in event:
        return "requester"
    if kind == "on":
        return "wipe" if event.get("wiped") else "restart"
    if kind == "stop":
        return "freeze" if event.get("frozen") else "stop"
    if kind == "cut":
        return "oneway" if event.get("oneway") else "cut"
    if kind in ("unreadable", "restarts"):  # a node whose storage failed says `restarts`, whatever made it fail
        return "unread"
    return kind if kind in ("corrupt", "hang", "forget") else None


def scene_of(events: Sequence[dict[str, Any]], nodes: int) -> dict[str, Any]:
    """What the run is of, for the page's choices, by its events: nodes destroyed and nothing else is the scene
    "destroyed", with the percent of the nodes and the number of blows; nothing done to it, "undisturbed"; anything
    else, "faults", with each kind of fault that was done to it, in the order of FAULTS. A blow is the processes that
    ended within half a second of its first, as the page's fold counts them (page/timeline.js): real processes killed
    at once do not end at one instant."""
    done = {fault_of(e) for e in events} - {None}
    if done:
        return {"name": "faults", "faults": [fault for fault in FAULTS if fault in done]}
    off = [e for e in events if e["e"] == "off"]
    if not off:
        return {"name": "undisturbed"}
    blows: list[float] = []  # when each began
    for time in sorted(e["t"] for e in off):
        if not blows or time - blows[-1] >= BLOW_S:
            blows.append(time)
    return {
        "name": "destroyed",
        "destroyed": round(100 * len({e["node"] for e in off}) / nodes),
        "blows": len(blows),
    }


def timeline_of(lines: list[line.Line]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(run, events) of a run's Lines: the timeline's first line, and its events, each {"t", "e": its kind, and what
    it carries}; a node's event has its `node`. The run's `recoveries` are each [[when, the part it is in from then],
    ...], with part -1 from its end, if it ended, and its `stalls` are each recovery's (stalls_of). ValueError when no
    `run` event says what the run is."""
    run, events = None, []
    for x in lines:
        if x.is_counts or x.kind in NOT_FOR_THE_PAGE:
            continue
        if x.kind == "run":
            run = dict(x.values)
            continue
        events.append(line.event(x))
    if run is None:
        raise ValueError("no `run` event: not a run's output, or one from before the processes wrote events")
    if run.get("version") != line.VERSION:
        raise ValueError(f"the run's events are of version {run.get('version')}, not {line.VERSION}")
    del run["version"]
    run["prompt"] = {"tokens": run["prompt"]}
    run["allreduces"] = {"handoff": record.HANDOFF_ALLREDUCE, "head": record.HEAD_ALLREDUCE}
    run["scene"] = scene_of(events, run["nodes"])
    read = record.Run(lines)
    found = recoveries(read)
    run["recoveries"] = [parts_of(recovery) for recovery in found]
    run["stalls"] = [stalls_of(read, recovery) for recovery in found]
    return run, events


def parts_of(recovery: Recovery) -> list[list[float]]:
    """a recovery for the page: [[when, the part it is in from then], ...], the last with part -1 if it ended"""
    ended = [[recovery.ends, -1]] if recovery.ends == recovery.ends else []
    return [[since, part] for since, part in recovery.parts] + ended


def stalls_of(run: record.Run, recovery: Recovery) -> list[list[float | None]]:
    """a recovery's stalls for the page, one after another: [[since, until (None: the run's record ends first), how
    long the request may stand there at the most by the run's bound (None: no bound holds, as the recovery is not
    timed or the run gives none)], ...]. The bound is the one the run is judged by (experiments.record.verdict)."""
    timed = recovery.is_timed and bool(run.bound)
    return [
        [
            stall.since,
            stall.until if stall.until == stall.until else None,
            round(sum(limits(run, recovery, stall)), 3) if timed else None,
        ]
        for stall in recovery.stalls
    ]


def said_of(run: dict[str, Any], texts: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """the run's `prompt` with its text: of these requests (experiments.playback.request_text's), the one whose prompt
    is as long as the run's, its answer as far as the run asks for tokens; None: of none of them"""
    for text in texts:
        if text["tokens"] == run["prompt"]["tokens"]:
            return {**text, "answer": text["answer"][: run["tokens"]]}
    return None


def said_in(run_dir: Path, model: str) -> dict[str, Any]:
    """the `prompt`, with its text, of the first request of a real run's directory, by the vocabulary of the model's
    file"""
    prompt, answer = (
        [int(token) for token in (run_dir / name).read_text().split()] for name in ("prompt0.txt", "reference0.txt")
    )
    return text_of(prompt, answer, model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file a process of the run wrote, or a real run's directory")
    parser.add_argument("--title")
    parser.add_argument("--version", help="the code's commit")
    parser.add_argument("--said", type=Path, help="the request's text: a file of experiments.playback.request_text's")
    parser.add_argument(
        "--model",
        help="of a run directory: the model's GGUF file that holds its metadata, by which "
        "the run's prompt and reference are turned into text",
    )
    args = parser.parse_args()
    try:
        lines = record.read(*args.outputs).lines
        run, events = timeline_of(lines)
    except ValueError as e:
        raise SystemExit(f"experiments.playback.timeline: {e}") from e
    run |= {k: v for k, v in (("version", args.version), ("title", args.title)) if v}
    if args.said:
        said = said_of(run, [json.loads(args.said.read_text())])
        if said is None:
            raise SystemExit(f"experiments.playback.timeline: {args.said}: its prompt is not as long as the run's")
        run["prompt"] = said
    elif args.model:
        run_dir = next((Path(output) for output in args.outputs if Path(output).is_dir()), None)
        if run_dir is None:
            raise SystemExit(
                "experiments.playback.timeline: --model is for a run's directory (its prompt0.txt and reference0.txt)"
            )
        run["prompt"] = said_in(run_dir, args.model)
    playback.write(run, events, sys.stdout)
    print(f"{len(events)} events of {len(lines)} lines that say something", file=sys.stderr)


if __name__ == "__main__":
    main()
