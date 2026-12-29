"""A run's timeline for the page (timeline.md), of the run's own output: the events its processes wrote (common/line.h),
those of one output or of several put in the order of their times, an event a line, each a JSON object.

  simulate $ARGS --events run.events && uv run -m experiments.playback.timeline run.events > run.timeline
  uv run -m experiments.playback.timeline runs/runtime/<run> --model weights/<first file>.gguf > run.timeline

An output is as experiments.record reads it: a file a process wrote, or a real run's directory. The timeline goes to
stdout. It has every event but those that say where within a step a node is (NOT_FOR_THE_PAGE), which the page does
not draw; experiments.record.steps reads them of the run's output.
Its first line is the run (the event `run`, which whoever ran the experiment wrote), with what the events come to
(`scene`, and `recoveries`: experiments.record.recoveries) and what only the one who makes the timeline knows: --title,
--version, --most (the run destroys as many nodes as the request goes on after), and the request's text: --said, a file
of experiments.playback.request_text's, with :n its answer's first n tokens; or, of a real run's directory, --model, the
model's file, by whose vocabulary the run's own prompt and reference are turned into text.

Whether the run passed is not asked here: experiments.record.verdict says."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common import line
from experiments import playback, record
from experiments.playback.request_text import text_of
from experiments.record.recoveries import Recovery, recoveries

# the events that the page does not draw: where within a step a node waits; and what the run says of itself for
# whoever judges it (experiments/record)
NOT_FOR_THE_PAGE = ("allreduce_started", "allreduce_done", "expected", "bound", "problem", "part")

# what whoever runs the experiment does to a run besides destroying nodes: a run with one of these is of "faults"
OTHER_FAULTS = ("on", "stop", "cont", "cut", "heal", "corrupt", "hang", "forget", "unreadable", "restarts")


def scene_of(events: Sequence[dict[str, Any]], nodes: int, most: bool = False) -> dict[str, Any]:
    """What the run is of, for the page's choices, by its events: nodes destroyed and nothing else is the scene
    "destroyed", with the percent of the nodes and the number of blows (the times); nothing done to it, "undisturbed";
    anything else, "faults". most: the run was made to destroy as many as the request goes on after, which the page
    offers as its greatest choice whatever the percent."""
    off = [e for e in events if e["e"] == "off"]
    if any(e["e"] in OTHER_FAULTS for e in events) or any("node" not in e for e in off):
        return {"name": "faults"}
    if not off:
        return {"name": "undisturbed"}
    scene = {
        "name": "destroyed",
        "destroyed": round(100 * len({e["node"] for e in off}) / nodes),
        "blows": len({e["t"] for e in off}),
    }
    return {**scene, "max": True} if most else scene


def timeline_of(lines: list[line.Line], most: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(run, events) of a run's Lines: the timeline's first line, and its events, each {"t", "e": its kind, and what
    it carries}; a node's event has its `node`. The run's `recoveries` are each [[when, the part it is in from then],
    ...], with part -1 from its end, if it ended. ValueError when no `run` event says what the run is."""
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
    run["scene"] = scene_of(events, run["nodes"], most)
    run["recoveries"] = [parts_of(found) for found in recoveries(record.Run(lines))]
    return run, events


def parts_of(recovery: Recovery) -> list[list[float]]:
    """a recovery for the page: [[when, the part it is in from then], ...], the last with part -1 if it ended"""
    ended = [[recovery.ends, -1]] if recovery.ends == recovery.ends else []
    return [[since, part] for since, part in recovery.parts] + ended


def read_request_text(name: str) -> dict[str, Any]:
    """A request's text from experiments.playback.request_text's file; name:n, with the first n tokens of its answer."""
    path, _, tokens = name.partition(":")
    text = json.loads(Path(path).read_text())
    return {**text, "answer": text["answer"][: int(tokens) if tokens else None]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file a process of the run wrote, or a real run's directory")
    parser.add_argument("--title")
    parser.add_argument("--version", help="the code's commit")
    parser.add_argument(
        "--most",
        action="store_true",
        help="the run destroys as many nodes as the request goes on after (the page's MAX)",
    )
    parser.add_argument(
        "--said",
        help="the request's text: a file of experiments.playback.request_text's (:n, its answer's first n tokens)",
    )
    parser.add_argument(
        "--model",
        help="of a run directory: the model's GGUF file that holds its metadata, by which "
        "the run's prompt and reference are turned into text",
    )
    args = parser.parse_args()
    try:
        lines = record.read(*args.outputs).lines
        run, events = timeline_of(lines, args.most)
    except ValueError as e:
        raise SystemExit(f"experiments.playback.timeline: {e}") from e
    run |= {k: v for k, v in (("version", args.version), ("title", args.title)) if v}
    if args.said:
        run["prompt"] = read_request_text(args.said)
    elif args.model:
        run_dir = next((Path(output) for output in args.outputs if Path(output).is_dir()), None)
        if run_dir is None:
            raise SystemExit(
                "experiments.playback.timeline: --model is for a run's directory (its prompt0.txt and reference0.txt)"
            )
        prompt, answer = (
            [int(token) for token in (run_dir / name).read_text().split()] for name in ("prompt0.txt", "reference0.txt")
        )
        run["prompt"] = text_of(prompt, answer, args.model)
    playback.write(run, events, sys.stdout)
    print(f"{len(events)} events of {len(lines)} lines that say something", file=sys.stderr)


if __name__ == "__main__":
    main()
