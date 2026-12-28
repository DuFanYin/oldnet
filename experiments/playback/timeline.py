"""A run's timeline for the page (timeline.md), of the run's own output: the events its processes wrote (common/line.h),
those of one output or of several put in the order of their times, an event a line, each a JSON object.

  simulate $ARGS --events run.events && uv run -m experiments.playback.timeline run.events > run.timeline
  uv run -m experiments.playback.timeline runs/runtime/<run> --model weights/<first file>.gguf --check > run.timeline

An output is a file a process wrote (the simulator's --events file, or what it printed with --verbose; a node's log),
or a real run's directory, which stands for its run.log, node<i>.log and requester<k>.log. The timeline goes to
stdout. Its first line is the run (the event `run`, which whoever ran the experiment wrote), with what the events come
to (`scene`) and what only the one who makes the timeline knows: --title, --version, --most (the run destroys as many
nodes as the request goes on after), and the request's text: --said, a file of experiments.playback.request_text's, with
:n its answer's first n tokens; or, of a real run's directory, --model, the model's file, by whose vocabulary the run's
own prompt and reference are turned into text.

--check: the events are held against what else the run says, and against what the protocol promises. Of each node that
ran in one process, at each of its counts lines: the steps its events say it went through by then are no more than
those its compute side counted there, and those no more than the steps its events say it had begun. And no
node's KV cache of a request it goes on with goes back for another's sake: before each that does, the node moved to
another shard, or its compute side lost the KV cache (one that restarted, or took another request up, has a KV cache
anew). In a simulation, whose oracle counts them too, both counts are the same."""
import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from common import line
from experiments import playback
from experiments.playback.request_text import text_of

# what whoever runs the experiment does to a run besides destroying nodes: a run with one of these is of "faults"
OTHER_FAULTS = ("on", "stop", "cont", "cut", "heal", "corrupt", "hang", "forget", "unreadable", "restarts")


def outputs(path):
    """the files an output stands for: itself, or a run directory's, the experiment's first"""
    path = Path(path)
    if not path.is_dir():
        return [path]

    def numbered(pattern):
        return sorted(path.glob(pattern), key=lambda log: int("".join(c for c in log.stem if c.isdigit()) or 0))

    return [log for log in [path / "run.log"] if log.exists()] + numbered("node*.log") + numbered("requester*.log")


def lines_of(paths):
    """the Lines of the outputs, in the order of their times; those of one time in the order of the files, and of
    one file in its own"""
    found = []
    for path in paths:
        with open(path, errors="replace") as f:
            found += [x for x in map(line.read, f) if x]
    return sorted(found, key=lambda x: x.time)


def scene_of(events, nodes, most=False):
    """What the run is of, for the page's choices, by its events: nodes destroyed and nothing else is the scene
    "destroyed", with the percent of the nodes and the number of blows (the times); nothing done to it, "undisturbed";
    anything else, "faults". most: the run was made to destroy as many as the request goes on after, which the page
    offers as its greatest choice whatever the percent."""
    off = [e for e in events if e["e"] == "off"]
    if any(e["e"] in OTHER_FAULTS for e in events) or any("node" not in e for e in off):
        return {"name": "faults"}
    if not off:
        return {"name": "undisturbed"}
    scene = {"name": "destroyed", "destroyed": round(100 * len({e["node"] for e in off}) / nodes),
             "blows": len({e["t"] for e in off})}
    return {**scene, "max": True} if most else scene


def timeline_of(lines, most=False):
    """(run, events) of a run's Lines: the timeline's first line, and its events, each {"t", "e": its kind, and what
    it carries}; a node's event has its `node`. ValueError when no `run` event says what the run is."""
    run, events = None, []
    for x in lines:
        if x.is_counts:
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
    return run, events


def steps_differ(lines):
    """--check: (how many nodes were looked at, [what is wrong]). Of each node with one `start`, at each counts line of
    its steps: done <= counted <= started, the events counted up to that line. A node's lines are in its own order,
    and it writes a counts line now and then: one that was killed has none at its end."""
    starts, done, started, counted, wrong = Counter(), Counter(), Counter(), set(), {}
    for x in lines:
        if not x.speaker.startswith("node "):
            continue
        node = x.number
        if x.kind == "start":
            starts[node] += 1
        elif x.kind == "step_done":
            done[node] += 1
        elif x.kind == "step_started":
            started[node] += 1
        elif x.kind == "counts steps":      # the simulator's: steps; a real node's: decode's and the prompt's
            counted.add(node)
            steps = sum(v for k, v in x.values.items() if k in ("steps", "decode_steps", "prompt_steps"))
            if not done[node] <= steps <= started[node]:
                wrong.setdefault(node, f"node {node}: through {done[node]} steps, its compute side counted {steps}, "
                                       f"begun {started[node]}")
    looked = [node for node in sorted(counted) if starts[node] == 1]
    return len(looked), [wrong[node] for node in looked if node in wrong]


# The order in which a node says what one input did to it (protocol/node/state.h; tests/experiments/playback/
# test_timeline.py holds this copy to it). `pulled` is said before `storage` or after it.
EVENT_ORDER = {"assigned": 0, "pulled": 1, "storage": 1, "ready": 2, "request_started": 3, "dropped": 4, "step_done": 5,
         "step_started": 6}


@dataclass
class InputEffects:
    """What one input did to a node, as far as its events have said it."""
    time: float
    order: int = 0              # the place in EVENT_ORDER of the last of these events
    moved: bool = False         # the node went to another shard
    dropped: int | None = None  # the last step of the KV cache it let go of; None if it let go of none, or had one as
                                # far at once

    def includes(self, event):
        """whether the node's next event is of this input too: it has the same time and comes later in the order"""
        order = EVENT_ORDER[event.kind]
        both_of_storage = order == self.order == EVENT_ORDER["storage"]     # `pulled` and `storage`, either first
        return event.time == self.time and (order > self.order or both_of_storage)

    def add(self, event):
        """the node's next event is of this input: what it says the input did"""
        self.order = EVENT_ORDER[event.kind]
        if event.kind == "assigned":
            self.moved = True
        elif event.kind == "dropped" and event.values["cache"] >= 0:
            self.dropped = event.values["cache"]
        elif event.kind == "step_done" and self.dropped is not None and event.values["step"] >= self.dropped:
            self.dropped = None     # it did not go back: it has another as far


def count_rollbacks(lines):
    """--check: the KV caches that went back, to an earlier step or to none, while their node went on with the request:
    (how many, [each that was by nothing of the node's own])."""
    count, for_others = 0, []
    last_input = {}     # by node: what its last input did
    lost = set()        # the nodes whose compute side said it lost a KV cache, and which have let go of none since

    def end_input(node):
        nonlocal count
        effects = last_input.pop(node, None)
        if effects is None or effects.dropped is None:
            return
        count += 1
        if not effects.moved and node not in lost:
            for_others.append(f"node {node} at {effects.time:.3f} s let go of its KV cache of step {effects.dropped}")
        lost.discard(node)

    for x in lines:
        if not x.speaker.startswith("node "):
            continue
        node = x.number
        if x.kind == "kv_cache_lost":
            lost.add(node)
        elif x.kind == "start":
            end_input(node)
            lost.discard(node)
        elif x.kind in EVENT_ORDER:
            if node not in last_input or not last_input[node].includes(x):
                end_input(node)
                last_input[node] = InputEffects(x.time)
            last_input[node].add(x)
            if x.kind == "request_started":
                lost.discard(node)
    for node in list(last_input):
        end_input(node)
    return count, for_others


def rollbacks_differ(lines):
    """--check: (how many KV caches went back, [what is wrong])."""
    count, for_others = count_rollbacks(lines)
    wrong = [f"{x}, and it neither moved nor lost it" for x in for_others]
    end = next((x.values for x in reversed(lines) if x.kind == "end"), {})
    if "taken_back" in end and (end["taken_back"], end["taken_back_for_others"]) != (count, len(for_others)):
        wrong.append(f"by the events {count} KV caches went back, {len(for_others)} of them for others; the oracle "
                     f"counted {end['taken_back']} and {end['taken_back_for_others']}")
    return count, wrong


def read_request_text(name):
    """A request's text from experiments.playback.request_text's file; name:n, with the first n tokens of its answer."""
    path, _, tokens = name.partition(":")
    text = json.loads(Path(path).read_text())
    return {**text, "answer": text["answer"][:int(tokens) if tokens else None]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("outputs", nargs="+", help="a file a process of the run wrote, or a real run's directory")
    parser.add_argument("--title")
    parser.add_argument("--version", help="the code's commit")
    parser.add_argument("--most", action="store_true",
                        help="the run destroys as many nodes as the request goes on after (the page's MAX)")
    parser.add_argument("--said", help="the request's text: a file of experiments.playback.request_text's (:n, its "
                                       "answer's first n tokens)")
    parser.add_argument("--model", help="of a run directory: the model's GGUF file that holds its metadata, by which "
                                        "the run's prompt and reference are turned into text")
    parser.add_argument("--check", action="store_true",
                        help="hold the events against what else the run says, and against what the protocol promises "
                             "of a node's KV cache")
    args = parser.parse_args()
    lines = lines_of([path for output in args.outputs for path in outputs(output)])
    try:
        run, events = timeline_of(lines, args.most)
    except ValueError as e:
        raise SystemExit(f"experiments.playback.timeline: {e}") from e
    run |= {k: v for k, v in (("version", args.version), ("title", args.title)) if v}
    if args.said:
        run["prompt"] = read_request_text(args.said)
    elif args.model:
        run_dir = next((Path(output) for output in args.outputs if Path(output).is_dir()), None)
        if run_dir is None:
            raise SystemExit("experiments.playback.timeline: --model is for a run's directory (its prompt0.txt and "
                             "reference0.txt)")
        prompt, answer = ([int(token) for token in (run_dir / name).read_text().split()]
                          for name in ("prompt0.txt", "reference0.txt"))
        run["prompt"] = text_of(prompt, answer, args.model)
    playback.write(run, events, sys.stdout)
    print(f"{len(events)} events of {len(lines)} lines that say something", file=sys.stderr)
    if args.check:
        looked, steps = steps_differ(lines)
        print(f"check: {looked} nodes that ran in one process, {len(steps)} whose steps do not agree", file=sys.stderr)
        rollback_count, others = rollbacks_differ(lines)
        print(f"check: {rollback_count} KV caches went back while their request went on, {len(others)} not as they "
              "are to",
              file=sys.stderr)
        for wrong in steps + others:
            print(f"  {wrong}", file=sys.stderr)
        if steps or others:
            raise SystemExit("check: failed")


if __name__ == "__main__":
    main()
