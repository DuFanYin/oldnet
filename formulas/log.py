"""The log: what a node writes of a step of its stage, and what that takes.

taken      what the stage before handed on, its handoff's sum, the sums of the stage's own all-reduces: a step needs
           no more of others, so they are what a node takes of its stage to fill its log, and reads of it to replay
made       what the stage hands on (the same on all its nodes), and the node's own partial sum of that handoff. Not
           its partial sums of the other all-reduces: their sums are there
written    n e + b / R beside the compute (e an access of the storage, R its rate)
"""

from . import facts


def allreduces(stage):
    """the bytes of the stage's own all-reduces' sums, one each"""
    return [own + added for own, added in facts.profile()["allreduce"][stage]]


def taken(stage):
    """the bytes of the values a step takes, one each"""
    p = facts.profile()
    return ([p["handed_bytes"], p["partial_bytes"]] if stage else []) + allreduces(stage)


def made(stage):
    p, last = facts.profile(), stage == facts.layout()[0] - 1
    return [] if last else [p["handed_bytes"], p["partial_bytes"]]


def on_storage_s(values):
    dev = facts.device()
    return (len(values) * dev["storage_ms"] + sum(values) / dev["storage_mbs"] / 1e3) / 1e3


def main():
    G, P, _ = facts.layout()
    dev = facts.device()
    facts.head(
        f"{G} x {P}, a token decoded; the storage {dev['storage_mbs']:.0f} MB/s, {dev['storage_ms']} ms an access"
    )
    for name, g in (("stage0", 0), ("middle", 1), ("last", G - 1)):
        cell, of_others = taken(g) + made(g), sum(taken(g)) / 1e3
        facts.say(f"cell_{name}_kb", f"{sum(cell) / 1e3:.0f}", f"{len(cell)} values, {of_others:.0f} KB of them taken")
        facts.say(f"written_{name}_ms", f"{on_storage_s(cell) * 1e3:.1f}")
        facts.say(f"log_2048_{name}_gb", f"{2048 * sum(cell) / 1e9:.2f}")
    facts.say("cell_middle_taken_kb", f"{sum(taken(1)) / 1e3:.0f}")


if __name__ == "__main__":
    main()
