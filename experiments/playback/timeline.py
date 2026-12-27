"""A run's timeline for the page (timeline.md), of the run's own output: the events its processes wrote (common/line.h),
those of one output or of several put in the order of their times, an event a line, each a JSON object.

  simulate $ARGS --events run.events && uv run -m experiments.playback.timeline run.events > run.timeline
  uv run -m experiments.playback.timeline runs/runtime/<run> --model weights/<first file>.gguf --check > run.timeline

An output is a file a process wrote (the simulator's --events file, or what it printed with --verbose; a node's log),
or a real run's directory, which stands for its run.log, node<i>.log and requester<k>.log. The timeline goes to
stdout. Its first line is the run (the event `run`, which whoever ran the experiment wrote), with what the events come
to (`scene`) and what only the one who makes the timeline knows: --title, --version, --most (the run destroys as many
nodes as the request goes on after), and the request's text: --said, a file of experiments.playback.said's, with :n its
answer's first n tokens; or, of a real run's directory, --model, the model's file, by whose vocabulary the run's own
prompt and reference are turned into text.

--check: the events are held against what else the run says, and against what the protocol promises. Of each node that
ran in one process from the run's start to its end, the steps its events say it went through are no more than those
its compute side counted (its last counts line), and those no more than the steps its events say it began. And no
node's KV cache of a request it goes on with goes back for another's sake: before each that does, the node moved to
another shard, or its compute side lost the KV cache (one that started again, or took another request up, has a KV cache
anew). In a simulation, whose oracle counts them too, both counts are the same."""
import argparse
import json
import sys
from pathlib import Path

from common import line
from experiments import playback
from experiments.playback.said import text_of

# what whoever runs the experiment does to a run besides destroying nodes: a run with one of these is of "faults"
OTHER_FAULTS = ("on", "stop", "cont", "cut", "heal", "corrupt", "hang", "forget", "unreadable", "restarts")


def outputs(path):
    """the files an output stands for: itself, or a run directory's, the experiment's first"""
    path = Path(path)
    if not path.is_dir():
        return [path]

    def numbered(pattern):
        return sorted(path.glob(pattern), key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0))

    return [p for p in [path / "run.log"] if p.exists()] + numbered("node*.log") + numbered("requester*.log")


def lines_of(paths):
    """the Lines of the outputs, in the order of their times; those of one time in the order of the files, and of
    one file in its own"""
    found = []
    for p in paths:
        with open(p, errors="replace") as f:
            found += [x for x in map(line.read, f) if x]
    return sorted(found, key=lambda x: x.t)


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
        if x.counts:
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
    """--check: (how many nodes were looked at, [what is wrong]). Of each node with one `start` and a counts line of
    its steps: through <= counted <= begun."""
    starts, through, begun, counted = {}, {}, {}, {}
    for x in lines:
        if not x.who.startswith("node "):
            continue
        n = x.number
        if x.kind == "start":
            starts[n] = starts.get(n, 0) + 1
        elif x.kind == "step_done":
            through[n] = through.get(n, 0) + 1
        elif x.kind == "step_started":
            begun[n] = begun.get(n, 0) + 1
        elif x.kind == "counts steps":      # the simulator's: steps; a real node's: decode's and the prompt's
            counted[n] = sum(v for k, v in x.values.items() if k in ("steps", "decode_steps", "prompt_steps"))
    looked = [n for n in sorted(counted) if starts.get(n) == 1]
    return len(looked), [f"node {n}: through {through.get(n, 0)} steps, its compute side counted {counted[n]}, "
                         f"begun {begun.get(n, 0)}" for n in looked
                         if not through.get(n, 0) <= counted[n] <= begun.get(n, 0)]


# What one input did to a node is said in this order (protocol/node/state.h): an event that is not after the one before
# it in the order is of an input after it. (`pulled` is said before `storage` or after it)
ORDER = {"assigned": 0, "pulled": 1, "storage": 1, "ready": 2, "request_started": 3, "dropped": 4, "step_done": 5,
         "step_started": 6}


def taken_back(lines):
    """--check: the KV caches that went back, to an earlier step or to none, while their node went on with the request:
    (how many, [each that was by nothing of the node's own])."""
    count, for_others = 0, []
    at = {}     # by node: of its last input, when, the order of its last event, whether it moved, the KV cache dropped
    lost = set()        # the nodes whose compute side said it lost a KV cache, and which have dropped none since

    def over(n):
        nonlocal count
        x = at.pop(n, None)
        if x and x["dropped"] is not None:
            count += 1
            if not x["moved"] and n not in lost:
                for_others.append(f"node {n} at {x['t']:.3f} s let go of its KV cache of step {x['dropped']}")
            lost.discard(n)

    for x in lines:
        if not x.who.startswith("node ") or x.kind not in {*ORDER, "start", "kv_cache_lost"}:
            continue
        n = x.number
        if x.kind == "kv_cache_lost":
            lost.add(n)
            continue
        if x.kind == "start":
            over(n)
            lost.discard(n)
            continue
        now = at.get(n)
        if not now or now["t"] != x.t or ORDER[x.kind] < now["order"] or (ORDER[x.kind] == now["order"] != 1):
            over(n)
            now = at[n] = {"t": x.t, "order": 0, "moved": False, "dropped": None}
        now["order"] = ORDER[x.kind]
        if x.kind == "assigned":
            now["moved"] = True
        elif x.kind == "request_started":
            lost.discard(n)
        elif x.kind == "dropped" and x.values["cache"] >= 0:
            now["dropped"] = x.values["cache"]
        elif x.kind == "step_done" and now["dropped"] is not None and x.values["step"] >= now["dropped"]:
            now["dropped"] = None       # (another as far, at once: it did not go back)
    for n in list(at):
        over(n)
    return count, for_others


def taken_back_differ(lines):
    """--check: (how many KV caches went back, [what is wrong])."""
    count, for_others = taken_back(lines)
    wrong = [f"{x}, and it neither moved nor lost it" for x in for_others]
    end = next((x.values for x in reversed(lines) if x.kind == "end"), {})
    if "taken_back" in end and (end["taken_back"], end["taken_back_for_others"]) != (count, len(for_others)):
        wrong.append(f"by the events {count} KV caches went back, {len(for_others)} of them for others; the oracle "
                     f"counted {end['taken_back']} and {end['taken_back_for_others']}")
    return count, wrong


def said(name):
    """A request's text from experiments.playback.said's file; name:n, with the first n tokens of its answer."""
    path, _, tokens = name.partition(":")
    text = json.loads(Path(path).read_text())
    return {**text, "answer": text["answer"][:int(tokens) if tokens else None]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("outputs", nargs="+", help="a file a process of the run wrote, or a real run's directory")
    p.add_argument("--title")
    p.add_argument("--version", help="the code's commit")
    p.add_argument("--most", action="store_true",
                   help="the run destroys as many nodes as the request goes on after (the page's MAX)")
    p.add_argument("--said", help="the request's text: a file of experiments.playback.said's (:n, its answer's first n "
                                  "tokens)")
    p.add_argument("--model", help="of a run directory: the model's GGUF file that holds its metadata, by which the "
                                   "run's prompt and reference are turned into text")
    p.add_argument("--check", action="store_true", help="hold the events against what else the run says, and against "
                                                        "what the protocol promises of a node's KV cache")
    a = p.parse_args()
    lines = lines_of([f for o in a.outputs for f in outputs(o)])
    try:
        run, events = timeline_of(lines, a.most)
    except ValueError as e:
        raise SystemExit(f"experiments.playback.timeline: {e}") from e
    run |= {k: v for k, v in (("version", a.version), ("title", a.title)) if v}
    if a.said:
        run["prompt"] = said(a.said)
    elif a.model:
        d = next((Path(o) for o in a.outputs if Path(o).is_dir()), None)
        if d is None:
            raise SystemExit("experiments.playback.timeline: --model is for a run's directory (its prompt0.txt and "
                             "reference0.txt)")
        prompt, answer = ([int(x) for x in (d / f).read_text().split()] for f in ("prompt0.txt", "reference0.txt"))
        run["prompt"] = text_of(prompt, answer, a.model)
    playback.write(run, events, sys.stdout)
    print(f"{len(events)} events of {len(lines)} lines that say something", file=sys.stderr)
    if a.check:
        looked, steps = steps_differ(lines)
        print(f"check: {looked} nodes that ran in one process, {len(steps)} whose steps do not agree", file=sys.stderr)
        back, others = taken_back_differ(lines)
        print(f"check: {back} KV caches went back while their request went on, {len(others)} not as they are to",
              file=sys.stderr)
        for w in steps + others:
            print(f"  {w}", file=sys.stderr)
        if steps or others:
            raise SystemExit("check: failed")


if __name__ == "__main__":
    main()
