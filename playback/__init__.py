"""A run played back: its timeline (timeline.md: what happened in it, an event a line), the program that writes one
of a run's own output (timeline: the events its processes wrote, put in the order of their times), the page that
plays a timeline (page/, which pack writes with a timeline as one HTML file), and pauses, which says of a timeline
where the time of each long wait between two tokens went."""
import json

from experiments import line

VERSION = line.VERSION      # a timeline's events are the processes' own: it is of their version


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
