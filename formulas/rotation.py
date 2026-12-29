"""Shards served in turn: a decode token's time when a node serves m shards, not one, and so S / m nodes are enough.
Nothing in the protocol does it: a node is on one shard at a time, its weights in its memory.

A node's memory has room for one shard's weights: between a step of one of its shards and a step of the next, that
one's weights are read of the storage. By the rules a step is as it was (each of the P shards' partial sums, the
handoff) but for when a node can begin it: with its input there, and its shard's weights in.

  start(g, n) = max(end(g - 1, n), end(g', n') + R(g))   g' the stage its nodes had a step of before; end = start + s

s a stage's part of a token, t / G (as shard_lost has it), R its weights read. So the time a token takes in the end is
the largest, over the ways round, of what the way takes: by the stages alone, t; by a set of nodes alone, sum(s + R)
over its stages; or some of each. What decides is where in the pipeline a node's shards are:

  far apart     G / m stages: a node reads while the token is at the others. max(t, m (s + R))
  neighbours    stage g and the next (as the two halves of a block of 2 P shards are): every second stage waits for R
  one stage     no stage can begin its sums without all P partial sums, and between two of a step's all-reduces every
                shard's weights are wanted: all but one of the m read over again in the token's way, and their compute
                one after another: t + (m - 1) (G R + the compute)

Memory: beside the weights a node keeps what it cannot make again at once of each of its shards: the KV cache and the
request's values (other_shards_bytes).
"""

from collections.abc import Sequence

from . import facts, link, memory, token_time


def reads_s() -> list[float]:
    """by stage, a shard's weights read of the storage"""
    return [link.read_s(s["weights"]) for s in facts.plan().stages]


def period_s(sets: Sequence[Sequence[int]], tokens: int = 200) -> float:
    """A token's time in the end; sets: the stages that one set of nodes serves, a tuple each, all stages once."""
    G, reads = facts.layout()[0], reads_s()
    step = token_time.decode_s() / G
    set_of = {g: i for i, stages in enumerate(sets) for g in stages}
    assert sorted(set_of) == list(range(G)), "every stage is served by one set"
    free, now, ends = [0.0] * len(sets), 0.0, []
    for _ in range(tokens):
        for g in range(G):
            i = set_of[g]
            now = max(now, free[i] + (reads[g] if len(sets[i]) > 1 else 0.0)) + step
            free[i] = now
        ends.append(now)
    half = tokens // 2
    return (ends[-1] - ends[half - 1]) / (tokens - half)


def far_apart(m: int) -> list[tuple[int, ...]]:
    G = facts.layout()[0]
    assert G % m == 0
    return [tuple(range(g, G, G // m)) for g in range(G // m)]


def neighbours(m: int) -> list[tuple[int, ...]]:
    G = facts.layout()[0]
    return [tuple(range(g, min(g + m, G))) for g in range(0, G, m)]


def one_stage_s(m: int) -> float:
    inputs = token_time.target()
    compute = token_time.Token(inputs, token_time.NAMES).compute() / 1e3
    return token_time.decode_s() + (m - 1) * (sum(reads_s()) + compute)


def other_shards_bytes(m: int) -> float:
    """what a node has in its memory more for the m - 1 shards whose weights are not in it"""
    return (m - 1) * max(s["kv_cache"] + s["kept"] for s in facts.plan().stages)


def main() -> None:
    G, P, S = facts.layout()
    t = token_time.decode_s()
    facts.print_heading(f"{G} x {P}; a node serving m shards in turn; a token {t:.2f} s with one; none of it built")
    left = facts.device()["memory"] * memory.MIB - facts.plan(k=5).heaviest()["peak"]
    for m in (2, 4):
        facts.say(f"nodes_m{m}", -(-S // m), "nodes are enough")
        facts.say(f"far_apart_m{m}_s", f"{period_s(far_apart(m)):.1f}", f"a token, its shards {G // m} stages apart")
        facts.say(f"neighbours_m{m}_s", f"{period_s(neighbours(m)):.0f}", "... in stages one after another")
        facts.say(f"one_stage_m{m}_s", f"{one_stage_s(m):.0f}", "... all of one stage")
        facts.say(f"memory_m{m}_mib", memory.mib(other_shards_bytes(m)), f"more, of {memory.mib(left)} left")


if __name__ == "__main__":
    main()
