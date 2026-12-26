"""A simulator run's timeline (timeline.md), from what the run printed with --verbose --moments.

The run writes the same timeline itself with --timeline; this is for a run printed so.

  uv run -m playback.from_simulator out.txt --command "--stages 20 --P 16 ..." [--version c8c7e49] [--check]

The timeline goes to stdout; what was left out, and --check's comparison, to stderr. Nothing of the simulator is
changed for it: a line it prints already is an event (protocol_lines, LINES), a moment a fault can be aimed at
(--moments: only the token's and the request's end are events), or neither, and then it is counted and left out. A run
that has not ended (it stalled, or it still runs) has no summary: its timeline has no end, and --check has nothing to
compare."""
import argparse
import json
import re
import shlex
import sys

import playback
from emulator.host import parse_list
from playback.protocol_lines import N, event_of, kind_of, timed

# the simulator's own lines, after their time -> the event's kind and its keys, in the order of the pattern's groups
LINES = [
    (rf"simulation: node {N} off \(was on shard {N}\)", "off", ("node", None)),
    (rf"simulation: node {N} restarts(, its storage wiped)?", "on", ("node", "wiped")),
    (rf"simulation: requester {N} starts request {N}", "request", ("requester", "request")),
]
LINES = [(re.compile(p + "$"), kind, keys) for p, kind, keys in LINES]
MOMENT = re.compile(r"simulation: (before|after)-([a-z-]+): ")
RESULT = re.compile(r"simulation-result: (.*)$")


def events_of(lines):
    """(events, left): the events of a run's printed lines, and how many lines of each other kind were left out
    (a kind is the line with its numbers taken out)."""
    events, left, tokens = [], {}, 0
    for line in lines:
        line = line.rstrip("\n")
        if m := RESULT.match(line):
            result = dict(kv.split("=", 1) for kv in m[1].split())
            events.append({"t": float(result["t_end"]), "e": "end", "result": result})
            continue
        at = timed(line)
        if not at:
            if line.strip():
                kind = "(no time) " + kind_of(line)
                left[kind] = left.get(kind, 0) + 1
            continue
        t, said = at
        if mm := MOMENT.match(said):
            if mm[1] == "after" and mm[2] == "token":
                tokens += 1
                events.append({"t": t, "e": "token", "n": tokens})
            elif mm[1] == "after" and mm[2] == "done":
                events.append({"t": t, "e": "done"})
            continue
        if e := event_of(t, said):
            events.append(e)
            continue
        for pattern, kind, keys in LINES:
            if g := pattern.match(said):
                events.append({"t": t, "e": kind, **{k: v is not None if k == "wiped" else int(v)
                                                     for k, v in zip(keys, g.groups(), strict=True) if k}})
                break
        else:
            left[kind_of(said)] = left.get(kind_of(said), 0) + 1
    return events, left


def scene_of(faults, nodes, most=False):
    """What the run is of, for the page's choices, from its --fault arguments: nodes destroyed and nothing else
    (killrand:<share>@<time>, kill:<nodes>@<time>) is the scene "destroyed", with the percent of the nodes and the
    number of blows (the times); no fault, "undisturbed"; any other, "faults". most: the run was made to destroy as
    many as the request goes on after, which the page offers as its greatest choice whatever the percent."""
    if not faults:
        return {"name": "undisturbed"}
    share, times = 0.0, set()
    for f in faults:
        kind, _, rest = f.partition(":")
        what, _, when = rest.partition("@")
        if kind == "killrand":
            share += float(what)
        elif kind == "kill":
            share += len(parse_list(what)) / nodes
        else:
            return {"name": "faults"}
        times.add(when)
    scene = {"name": "destroyed", "destroyed": round(100 * share), "blows": len(times)}
    return {**scene, "max": True} if most else scene


def run_of(events, command, version, title, said=None, most=False):
    """The timeline's first line: the layout of the run's arguments, the nodes of its summary (a run that has not
    ended: the greatest node an event names)."""
    args = shlex.split(command)

    def arg(name, default=None):
        return int(args[args.index(name) + 1]) if name in args else default

    stages, per_stage = arg("--stages"), arg("--P")
    if stages is None or per_stage is None:
        raise SystemExit("the run's arguments (--command) are to give --stages and --P")
    end = next((e for e in events if e["e"] == "end"), None)
    nodes = int(end["result"]["nodes"]) if end else 1 + max(e.get("node", -1) for e in events)
    run = {"source": "simulator", "stages": stages, "shards_per_stage": per_stage, "nodes": nodes}
    if (n := arg("--n-gen")) is not None:
        run["tokens"] = n
    run["scene"] = scene_of([args[i + 1] for i, x in enumerate(args[:-1]) if x == "--fault"], nodes, most)
    run["command"] = command
    if version:
        run["version"] = version
    if title:
        run["title"] = title
    if (n := arg("--prompt")) is not None:
        run["prompt"] = {"tokens": n}
    if said:
        # the text of a prompt as long as the run's, from a run of the real model (said.py): the simulator's model
        # has a token's cost and not its text
        if arg("--prompt") != said["tokens"]:
            raise SystemExit(f"the run's prompt is {arg('--prompt')} tokens, the text given is of {said['tokens']}")
        if run.get("tokens", 0) > len(said["answer"]):
            raise SystemExit(f"the run asks for {run['tokens']} tokens, the text given has {len(said['answer'])}")
        run["prompt"].update(text=said["text"], answer=said["answer"][:run.get("tokens")])
    return run


def differences(run, events):
    """--check: (name, the timeline's, the run's) for each count the run's summary gives; with several requests the
    tokens are of none in particular and are not compared."""
    end = next((e for e in events if e["e"] == "end"), None)
    if not end:
        return None
    mine, its = playback.fold(run, events), end["result"]
    names = ["alive", "moves", "take_overs", "admissions", "done"]
    names = ["alive", "moves", "done"]
    rows = [(n, mine[n], int(its[n])) for n in names if n in its]
    if int(its.get("requests", 1)) == 1 and "tokens" in run and int(its.get("done", 0)) == 1:
        rows.append(("tokens", mine["tokens"], run["tokens"]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("output", help="what the run printed (--verbose --moments); - for stdin")
    p.add_argument("--command", required=True, help="the run's arguments, or @file that holds them")
    p.add_argument("--version", help="the code's commit")
    p.add_argument("--title")
    p.add_argument("--said", help="the request's text (said.py's): of a prompt as long as the run's")
    p.add_argument("--most", action="store_true",
                   help="the run destroys as many nodes as the request goes on after (the page's MAX)")
    p.add_argument("--check", action="store_true", help="compare the timeline's end with the run's summary")
    a = p.parse_args()
    command = open(a.command[1:]).read().strip() if a.command.startswith("@") else a.command
    with (sys.stdin if a.output == "-" else open(a.output)) as f:
        events, left = events_of(f)
    said = json.load(open(a.said)) if a.said else None
    run = run_of(events, command, a.version, a.title, said, a.most)
    playback.write(run, events, sys.stdout)
    print(f"{len(events)} events; left out {sum(left.values())} lines of {len(left)} kinds", file=sys.stderr)
    for kind, n in sorted(left.items(), key=lambda kn: -kn[1])[:12]:
        print(f"  {n:7d}  {kind}", file=sys.stderr)
    if a.check:
        rows = differences(run, events)
        if rows is None:
            print("check: the run has no summary (it has not ended): nothing to compare", file=sys.stderr)
            return
        bad = [r for r in rows if r[1] != r[2]]
        for name, mine, its in rows:
            print(f"  check {name}: timeline {mine}, run {its}{'' if mine == its else '   DIFFERENT'}", file=sys.stderr)
        if bad:
            raise SystemExit(f"check: {len(bad)} of {len(rows)} differ")
        print(f"check: all {len(rows)} the same", file=sys.stderr)


if __name__ == "__main__":
    main()
