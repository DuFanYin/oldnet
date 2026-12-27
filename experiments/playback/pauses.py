"""Where the time of a run's pauses went: of a timeline, each wait between two tokens that is longer than usual, and
within it what happened when (nodes' processes ended, nodes assigned to other shards), so that a pause is read of the
run and not guessed.

  uv run -m experiments.playback.pauses a.timeline [--over 1.5]

A wait is a pause when it is longer than --over times the run's usual wait between two tokens (the median)."""
import argparse
import statistics
import sys
from itertools import pairwise

from experiments import playback

# the kinds of event a pause is told by, and what each is called
WHAT = {"off": "nodes' processes ended", "on": "nodes started again", "stop": "processes stopped for a while",
        "cont": "processes going on", "cut": "paths cut", "heal": "paths whole again",
        "assigned": "nodes assigned to another shard", "ready": "nodes ready"}


def pauses(events, over=1.5):
    """The run's usual wait between two tokens, and its pauses: each {after: the token before it, start, end, marks}.
    A mark is {t, until, kind, count}: a kind of WHAT that happened within the pause, the first and the last time it
    did, and how many times. The marks are in the order of their first times."""
    tokens = [event for event in events if event["e"] == "token"]
    waits = [later["t"] - earlier["t"] for earlier, later in pairwise(tokens)]
    if not waits:
        return None, []
    usual = statistics.median(waits)
    found = []
    for earlier, later in pairwise(tokens):
        if later["t"] - earlier["t"] <= over * usual:
            continue
        marks = {}
        for event in events:
            kind, time = event["e"], event["t"]
            if kind not in WHAT or not earlier["t"] < time <= later["t"]:
                continue
            if kind == "assigned" and event["was"] < 0:     # the shard a process starts on: it left none
                continue
            mark = marks.setdefault(kind, {"t": time, "until": time, "kind": kind, "count": 0})
            mark["until"], mark["count"] = time, mark["count"] + 1
        found.append({"after": earlier["n"], "start": earlier["t"], "end": later["t"],
                      "marks": sorted(marks.values(), key=lambda mark: mark["t"])})
    return usual, found


def table(usual, found, out):
    """The pauses as text: a line a mark, with the time since the line before it."""
    if usual is None:
        print("fewer than two tokens: no wait to speak of", file=out)
        return
    print(f"a token usually {usual:.3f} s after the one before; pauses: {len(found)}", file=out)
    for pause in found:
        print(f"\npause of {pause['end'] - pause['start']:.3f} s after token {pause['after']} "
              f"({pause['start']:.3f} to {pause['end']:.3f})", file=out)
        print(f"  {'at':>9}  {'since':>8}  what", file=out)
        line_before = pause["start"]
        for mark in pause["marks"]:
            what = f"{WHAT[mark['kind']]}: {mark['count']}"
            if mark["until"] > mark["t"]:
                what += f", until {mark['until']:.3f}"
            print(f"  {mark['t']:9.3f}  {mark['t'] - line_before:+8.3f}  {what}", file=out)
            line_before = mark["t"]
        print(f"  {pause['end']:9.3f}  {pause['end'] - line_before:+8.3f}  token {pause['after'] + 1}", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("timeline")
    parser.add_argument("--over", type=float, default=1.5, help="a pause is a wait longer than this many usual ones")
    args = parser.parse_args()
    with open(args.timeline) as f:
        _, events = playback.read(f)
    table(*pauses(events, args.over), sys.stdout)


if __name__ == "__main__":
    main()
