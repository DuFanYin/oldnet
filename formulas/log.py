"""The log: what a node writes of a step of its stage, and what that takes.

inputs     the output of the stage before, its handoff's sum, the sums of the stage's own all-reduces: a step needs
           no more of others, so they are what a node takes of its stage to fill its log, and reads of it to replay
produced   the stage output (the same on all its nodes), and the node's own partial sum of that handoff; of the last
           stage, at a step that yields a token, the head's sum and the stage's output, which is the head's input.
           Not its partial sums of the other all-reduces: their sums are there
left out   the table rows that a stage reading tables logs with each step: 3 KB a token on such a stage
written    n e + b / R beside the compute (e an access of the storage, R its rate)
"""

from . import facts


def allreduces(stage: int) -> list[int]:
    """the bytes of the stage's own all-reduces' sums, one each"""
    return [own + added for own, added in facts.profile()["allreduce"][stage]]


def inputs(stage: int) -> list[float]:
    """the bytes of the values a step takes, one each"""
    p = facts.profile()
    return ([p["handed_bytes"], p["partial_bytes"]] if stage else []) + allreduces(stage)


HEAD_SUM_BYTES = 8  # a shard's best token and its score


def produced(stage: int) -> list[float]:
    p, last = facts.profile(), stage == facts.layout()[0] - 1
    return [HEAD_SUM_BYTES, int(p["head_in_bytes"])] if last else [p["handed_bytes"], p["partial_bytes"]]


def on_storage_s(values: list[float]) -> float:
    dev = facts.device()
    return (len(values) * dev["storage_ms"] + sum(values) / dev["storage_mbs"] / 1e3) / 1e3


def main() -> None:
    G, P, _ = facts.layout()
    dev = facts.device()
    facts.print_heading(
        f"{G} x {P}, a token decoded; the storage {dev['storage_mbs']:.0f} MB/s, {dev['storage_ms']} ms an access"
    )
    for name, g in (("stage0", 0), ("middle", 1), ("last", G - 1)):
        step_values, of_others = inputs(g) + produced(g), sum(inputs(g)) / 1e3
        facts.say(
            f"cell_{name}_kb",
            f"{sum(step_values) / 1e3:.0f}",
            f"{len(step_values)} values, {of_others:.0f} KB of them taken",
        )
        facts.say(f"written_{name}_ms", f"{on_storage_s(step_values) * 1e3:.1f}")
        facts.say(f"log_2048_{name}_gb", f"{2048 * sum(step_values) / 1e9:.2f}")
    facts.say("cell_middle_taken_kb", f"{sum(inputs(1)) / 1e3:.0f}")


if __name__ == "__main__":
    main()
