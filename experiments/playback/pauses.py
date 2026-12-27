"""Where the time of a run's pauses went: of a timeline, each wait between two tokens that is longer than usual, and
within it what happened when (nodes' processes ended, nodes assigned to other shards), so that a
pause is read of the run and not guessed.

  uv run -m experiments.playback.pauses a.timeline [--over 1.5]

A wait is a pause when it is longer than --over times the run's usual wait between two tokens (the median)."""
import argparse
import statistics
import sys

from experiments import playback

WHAT = {"off": "nodes' processes ended", "on": "nodes started again", "stop": "processes stopped for a while",
        "cont": "processes going on", "cut": "paths cut", "heal": "paths whole again",
        "assigned": "nodes assigned to another shard", "ready": "nodes ready"}


def pauses(events, over=1.5):
    """The run's usual wait between two tokens, and its pauses: each {after: the token before it, start, end, marks},
    a mark being {t, until, kind, count} for every kind of WHAT that happened within the pause (its first and last
    time, how many), in the order of their first times."""
    tokens = [e for e in events if e["e"] == "token"]
    waits = [b["t"] - a["t"] for a, b in zip(tokens, tokens[1:], strict=False)]
    if not waits:
        return None, []
    usual = statistics.median(waits)
    found = []
    for a, b in zip(tokens, tokens[1:], strict=False):
        if b["t"] - a["t"] <= over * usual:
            continue
        marks = {}
        for e in events:
            if e["e"] == "assigned" and e["was"] < 0:       # the shard a process starts on: it left none
                continue
            if a["t"] < e["t"] <= b["t"] and e["e"] in WHAT:
                m = marks.setdefault(e["e"], {"t": e["t"], "until": e["t"], "kind": e["e"], "count": 0})
                m["until"], m["count"] = e["t"], m["count"] + 1
        found.append({"after": a["n"], "start": a["t"], "end": b["t"],
                      "marks": sorted(marks.values(), key=lambda m: m["t"])})
    return usual, found


def table(usual, found, out):
    """The pauses as text: a line a mark, with the time since the line before it."""
    if usual is None:
        print("fewer than two tokens: no wait to speak of", file=out)
        return
    print(f"a token usually {usual:.3f} s after the one before; pauses: {len(found)}", file=out)
    for p in found:
        print(f"\npause of {p['end'] - p['start']:.3f} s after token {p['after']} "
              f"({p['start']:.3f} to {p['end']:.3f})", file=out)
        print(f"  {'at':>9}  {'since':>8}  what", file=out)
        last = p["start"]
        for m in p["marks"]:
            what = f"{WHAT[m['kind']]}: {m['count']}"
            if m["until"] > m["t"]:
                what += f", until {m['until']:.3f}"
            print(f"  {m['t']:9.3f}  {m['t'] - last:+8.3f}  {what}", file=out)
            last = m["t"]
        print(f"  {p['end']:9.3f}  {p['end'] - last:+8.3f}  token {p['after'] + 1}", file=out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("timeline")
    p.add_argument("--over", type=float, default=1.5, help="a pause is a wait longer than this many usual ones")
    a = p.parse_args()
    with open(a.timeline) as f:
        _, events = playback.read(f)
    table(*pauses(events, a.over), sys.stdout)


if __name__ == "__main__":
    main()
