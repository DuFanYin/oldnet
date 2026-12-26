"""The protocol's lines that are a timeline's events (timeline.md): the nodes say them by the same code in the simulator
and in a real run (protocol/node.cpp, protocol/coordinator/coordinator.cpp), so both are read here."""
import re

N = r"(-?\d+)"
REQUEST = r"(\d+/\d+)"
# a line after its time -> the event's kind and its keys, in the order of the pattern's groups
LINES = [
    (rf"node {N}: ready on shard {N}", "ready", ("node", "shard")),
    (rf"node {N}: assigned shard {N} \(was {N}\)", "assigned", ("node", "shard", "was")),
    (rf"node {N}: takes the coordinator's role over", "coordinator", ("node",)),
    (rf"node {N}: steps down for {N}", "steps_down", ("node", "for")),
    (rf"node {N}: request {REQUEST} into lane {N} \(epoch \d+\)", "admitted", ("by", "request", "lane")),
]
LINES = [(re.compile(p + "$"), kind, keys) for p, kind, keys in LINES]
TIMED = re.compile(r"\s*(\d+\.\d+) (.*)$")


def timed(line):
    """(its time, what it says) of a line of a run's; None: it has no time"""
    m = TIMED.match(line)
    return (float(m[1]), m[2]) if m else None


def event_of(t, said):
    """the event a protocol's line is, said at t; None: none"""
    if "WRONG" in said:
        return {"t": t, "e": "wrong", "text": said}
    for pattern, kind, keys in LINES:
        if g := pattern.match(said):
            return {"t": t, "e": kind, **{k: v if k == "request" else int(v)
                                          for k, v in zip(keys, g.groups(), strict=True)}}
    return None


def kind_of(said):
    """a line that is no event, its numbers taken out: what it is counted by"""
    return re.sub(r"\b[0-9a-f]{16}\b|\d+(\.\d+)?", "N", said[:300])[:70]     # (a line can be thousands long)
