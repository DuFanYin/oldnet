"""A run played back: its timeline (timeline.md: what happened in it, an event a line), the programs that write one
(from_simulator: of what a simulator run printed; from_run: of a real run's directory; made_up: of no run, to draw
what no run says yet), the page that plays a timeline (page/, which pack writes with a timeline as one HTML file), and
pauses, which says of a timeline where the time of each long wait between two tokens went."""
import json

VERSION = 1


def write(run, events, out):
    """The timeline of run (its first line) and events, in the order given, to the text file out."""
    out.write(json.dumps({"timeline": VERSION, **run}, separators=(",", ":")) + "\n")
    for e in events:
        out.write(json.dumps(e, separators=(",", ":")) + "\n")


def read(lines):
    """(run, events) of a timeline's lines; ValueError when it is not one of this version."""
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        raise ValueError("an empty timeline")
    run = json.loads(lines[0])
    if run.get("timeline") != VERSION:
        raise ValueError(f"not a timeline of version {VERSION}: {lines[0][:80]}")
    return run, [json.loads(ln) for ln in lines[1:]]


def fold(run, events):
    """What a timeline comes to at its end, as the run's own summary names it: the nodes that run, and how many of
    each event there were. The page folds the same way (page/timeline.js)."""
    on = [True] * run["nodes"]
    counts = {}
    tokens = 0
    for e in events:
        k = e["e"]
        counts[k] = counts.get(k, 0) + 1
        if k == "off":
            on[e["node"]] = False
        elif k == "on":
            on[e["node"]] = True
        elif k == "token":
            tokens = max(tokens, e["n"])
    return {
        "alive": sum(on),
        "moves": counts.get("assigned", 0),
        "take_overs": counts.get("coordinator", 0),
        "admissions": counts.get("admitted", 0),
        "done": counts.get("done", 0),
        "tokens": tokens,
    }
