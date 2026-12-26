"""A real run's timeline (timeline.md), from its run directory (experiments.run).

  uv run -m playback.from_run runs/runtime/<run> [--model models/<first file>.gguf] [--version c8c7e49] [--check]

The timeline goes to stdout; what was left out, and --check's comparison, to stderr. The nodes' logs have the
protocol's events (protocol_lines, as a simulator run's), seen.json what the run did to the nodes and when its
requesters started, requester<k>.out when each token came; every time is the device's, since the logs' origin. --model:
the request's text with it, by the model's vocabulary. A node's process stopped for a while (SIGSTOP) and a cut are no
event of a timeline: they are counted among what is left out. The run's plan.txt says how many shards a node stores and
how many tokens of a prompt go at once. --check: each node that ran to the end counts its events
itself (its line "counts protocol"), and the timeline is to have as many of each."""
import argparse
import json
import re
import sys
from pathlib import Path

import playback
from emulator.host import parse_list
from experiments.run import faults
from playback.from_simulator import scene_of
from playback.protocol_lines import event_of, kind_of, timed
from playback.said import text_of

NODES = re.compile(r"(\w+) nodes? ([\d,-]+)$")
COUNTS = re.compile(r"^\s*([\d.]+) node \d+: counts protocol(.*)$", re.M)
# a node's count of its own events -> the event, as a timeline names it
COUNTED = {"moves": "assigned", "take_overs": "coordinator", "admissions": "admitted"}
COUNTED = {"moves": "assigned"}


def requests_of(d):
    """[(its requester's endpoint less the nodes', its prompt's tokens, its tokens, when each came, ms)] by request"""
    out = []
    for k in range(sum(1 for _ in d.glob("prompt*.txt"))):
        said = d / f"requester{k}.out"
        lines = dict(ln.split(" ", 1) for ln in said.read_text().splitlines() if " " in ln) if said.exists() else {}
        out.append((k, [int(x) for x in (d / f"prompt{k}.txt").read_text().split()],
                    [int(x) for x in lines.get("tokens", "").split()], [float(x) for x in lines.get("ms", "").split()]))
    return out


def experiments_events(happened, left):
    """what the run did to the nodes (faults.happened): off and on. One started again while it ran stops first"""
    events, off = [], set()
    for t, said in happened:
        m = NODES.match(said)
        what = m[1] if m else said.split()[0]
        if what not in ("kill", "restart", "wipe"):
            left[f"the run's: {what}"] = left.get(f"the run's: {what}", 0) + 1
            continue
        for n in parse_list(m[2]):
            if n not in off:
                events.append({"t": t, "e": "off", "node": n})
                off.add(n)
            if what != "kill":
                events.append({"t": t, "e": "on", "node": n, "wiped": what == "wipe"})
                off.discard(n)
    return events


def asked(argv, name):
    """the values of a run's option, in order"""
    return [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == name]


def planned(d):
    """a timeline's `store` and `chunk`, of the plan the nodes were given (plan.txt), when it is there"""
    plan = (d / "plan.txt").read_text() if (d / "plan.txt").exists() else ""
    return {k: int(m[1]) for k, said in (("store", "store"), ("chunk", "set chunk_len"))
            if (m := re.search(rf"^{said} (\d+)$", plan, re.M))}


def timeline_of(d, version=None, title=None, model=None, most=False):
    """(run, events, left): the timeline of run directory d, and how many lines of each other kind were left out"""
    d = Path(d)
    seen = json.loads((d / "seen.json").read_text())
    argv, left = seen["argv"], {}
    logs = {int(p.stem[4:]): p for p in d.glob("node*.log")}
    nodes = max(logs) + 1
    events = experiments_events(faults.happened(seen["events"]), left)
    for _, log in sorted(logs.items()):
        for line in log.read_text(errors="replace").splitlines():
            if not (at := timed(line)):
                continue            # what llama.cpp says as it loads
            if e := event_of(*at):
                events.append(e)
            elif ": counts " not in at[1]:
                left[kind_of(at[1])] = left.get(kind_of(at[1]), 0) + 1
    start = faults.requests_start(seen["events"])
    if start is None:
        raise SystemExit(f"{d}/seen.json: it does not say when the requesters started")
    later = {int(k) - 1: float(t) for k, _, t in (x.partition("@") for x in asked(argv, "--start"))}
    asks, requests = int((asked(argv, "--n-gen") or [32])[-1]), requests_of(d)
    tokens, done = [], 0
    for k, _, _, ms in requests:
        at = start + later.get(k, 0)
        events.append({"t": at, "e": "request", "requester": nodes + k, "request": 1})
        tokens += [at + x / 1e3 for x in ms]
        if len(ms) == asks:
            events.append({"t": at + ms[-1] / 1e3, "e": "done"})
            done += 1
    events += [{"t": t, "e": "token", "n": n} for n, t in enumerate(sorted(tokens), 1)]
    # what happened at once: the experiment's first, a token before the end it is of
    order = {"off": 0, "on": 1, "request": 2, "done": 4}
    events.sort(key=lambda e: (e["t"], order.get(e["e"], 3)))
    for e in events:
        e["t"] = round(e["t"], 3)
    end = {"nodes": nodes, "requests": len(requests), "done": done, "tokens": len(tokens),
           "alive": seen["left"]["nodes"] if seen.get("left") else None}
    events.append({"t": max(events[-1]["t"], round(start + seen["took"], 3)), "e": "end",
                   "result": {k: v for k, v in end.items() if v is not None}})
    run = {"source": "processes", "stages": int((asked(argv, "--stages") or [1])[-1]),
           "shards_per_stage": int((asked(argv, "--P") or [1])[-1]), "nodes": nodes, "tokens": asks,
           "scene": scene_of(asked(argv, "--fault"), nodes, most), "command": " ".join(argv), **planned(d)}
    run |= {k: v for k, v in (("version", version), ("title", title)) if v}
    prompt, answer = requests[0][1], [int(x) for x in (d / "reference0.txt").read_text().split()]
    run["prompt"] = text_of(prompt, answer, model) if model else {"tokens": len(prompt)}
    return run, events, left


def differences(d, run, events):
    """--check: [(what, the timeline's, the run's)]: what each node that ran to the end counted of its own events,
    summed over them, and the run's own end"""
    end, off, since = playback.fold(run, events), set(), {}
    for e in events:
        if e["e"] == "off":
            off.add(e["node"])
        elif e["e"] == "on":
            off.discard(e["node"])
            since[e["node"]] = e["t"]       # its counts are of its last process
    mine, its = dict.fromkeys(COUNTED, 0), dict.fromkeys(COUNTED, 0)
    until = {}
    for n in set(range(run["nodes"])) - off:
        last = [m for m in COUNTS.finditer((Path(d) / f"node{n}.log").read_text(errors="replace"))
                if float(m[1]) >= since.get(n, 0)]
        if not last:
            continue
        until[n] = float(last[-1][1])
        counts = dict(kv.split("=") for kv in last[-1][2].split())
        for k in COUNTED:
            its[k] += int(counts[k])
    of = {kind: k for k, kind in COUNTED.items()}
    for e in events:
        n = e.get("by", e.get("node"))
        if e["e"] in of and n in until and since.get(n, 0) <= e["t"] <= until[n]:
            mine[of[e["e"]]] += 1
    result = events[-1]["result"]
    return ([(k, mine[k], its[k]) for k in COUNTED] +
            [(k, end[k], result[k]) for k in ("alive", "done", "tokens") if k in result])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", help="its directory (runs/runtime/<run>)")
    p.add_argument("--model", help="the model's GGUF file that holds its metadata: the request's text")
    p.add_argument("--version", help="the code's commit")
    p.add_argument("--title")
    p.add_argument("--most", action="store_true",
                   help="the run destroys as many nodes as the request goes on after (the page's MAX)")
    p.add_argument("--check", action="store_true", help="compare the timeline with what the nodes counted")
    a = p.parse_args()
    run, events, left = timeline_of(a.run, a.version, a.title, a.model, a.most)
    playback.write(run, events, sys.stdout)
    print(f"{len(events)} events; left out {sum(left.values())} lines of {len(left)} kinds", file=sys.stderr)
    for kind, n in sorted(left.items(), key=lambda kn: -kn[1])[:12]:
        print(f"  {n:7d}  {kind}", file=sys.stderr)
    if a.check:
        rows = differences(a.run, run, events)
        for name, mine, its in rows:
            print(f"  check {name}: timeline {mine}, run {its}{'' if mine == its else '   DIFFERENT'}", file=sys.stderr)
        if any(mine != its for _, mine, its in rows):
            raise SystemExit("check: the timeline is not the run's")


if __name__ == "__main__":
    main()
