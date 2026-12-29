"""Recovery: a share f of the nodes destroyed at once, how long until the next token, segment by segment.

  1   gone: every node takes those destroyed as failed, F after the last word of each (link.last_word_s old as they
      went), whoever they are and however many
  2   filled: each node works out the same matching of the nodes to spare to the shards with no node, once a gossip
      period C, and goes if it is matched: a shard on average after C / 2, the last of v after C v / (v + 1). First go
      those that store the shard, then any
  3   the weights pulled: a block of c shards left with m storers fills min(m, c) of its vacant shards itself, none
      pulled; the rest are filled from outside, those nodes asking the m: the most over the blocks of D(m, j)
      (link.pull_s)
  4   the weights read of the storage: R; a node from another stage fills its log meanwhile, and the storage writes
      what it takes before it goes on reading: the values a step takes, of every step made so far (filled_written_s)
  5   the token under way: past the stage of the last shard to be ready, that shard's rows of the head are all it waits
      for; not there yet, that shard's replay and the stages from there on (shard_lost.later_s)

The kill sets and who goes where are drawn (draw); a block's nodes left are exact (survival.py).

These are the times to expect. The most a recovery is let take is reckoned apart (bound): found, F and what is said
twice told to all; the weights, each shard of those pulled one after another of one node, written and read.
"""

import random
import statistics as st
from collections.abc import Iterable
from typing import Any

from . import facts, link, log, replay, shard_lost, survival

DRAWS = 400  # kill sets a cell, drawn of a fixed seed
CELLS = {
    2: (0.25, 0.48),
    3: (0.50, 0.65),
    4: (0.50, 0.65),
    5: (0.25, 0.50, 0.65, 0.75),
}  # nodes a shard: shares destroyed


class Cluster:
    """The layout's nodes, k a shard, each storing the block of c shards its home is in (block: by home, which), and the
    times of a recovery, s: a failure's timeout, a gossip interval, a shard's weights read"""

    def __init__(self, k: int, c: int = facts.SHARDS_PER_NODE) -> None:
        self.G, self.P, self.S = facts.layout()
        self.N = self.S * k
        starts = survival.block_starts(self.S, c)
        self.block = [b for b in range(len(starts) - 1) for _ in range(starts[b], starts[b + 1])]
        self.F, self.C, self.R = link.settings()["failure_timeout_ms"] / 1e3, link.gossip_interval_s(), link.load_s()


def draw(cluster: Cluster, f: float, rng: random.Random) -> dict[str, Any]:
    """One kill set: feasible; when the last shard is filled (t_filled, from the fault), how many move, the weights'
    pull (the slowest block's) and the weights in (pull and read), how many nodes compute each shard then; who goes to
    which shard (goes), which of them pull (pulls), when each has its weights in (ready)."""
    N, S = cluster.N, cluster.S
    dead = set(rng.sample(range(N), int(f * N + 0.5)))
    alive = [n for n in range(N) if n not in dead]
    left = [0] * (cluster.block[-1] + 1)  # by block, the nodes that store it
    for n in alive:
        left[cluster.block[n % S]] += 1
    out: dict[str, Any] = {"feasible": len(alive) >= S and min(left) >= 1}
    if not out["feasible"]:
        return out
    on: list[list[int]] = [[] for _ in range(S)]
    for n in alive:
        on[n % S].append(n)
    vacant = [q for q in range(S) if not on[q]]
    # each shard's lowest node stays. The matching takes the pairs in one order, those first whose node stores the
    # shard, by a hash among them: at random here
    spare = [n for xs in on for n in xs[1:]]
    rng.shuffle(spare)
    of_block = [[n for n in spare if cluster.block[n % S] == b] for b in range(len(left))] if vacant else []
    rng.shuffle(vacant)
    goes = {q: of_block[cluster.block[q]].pop() for q in vacant if of_block[cluster.block[q]]}
    gone_to = set(goes.values())
    others = [n for n in spare if n not in gone_to]
    pulls = [q for q in vacant if q not in goes]
    goes |= dict(zip(pulls, others, strict=False))
    count = [len(xs) for xs in on]
    for q, n in goes.items():
        count[n % S] -= 1
        count[q] += 1
    pull_of = {}
    for b in {cluster.block[q] for q in pulls}:
        m, j = left[b], sum(cluster.block[q] == b for q in pulls)
        pull_of[b] = link.pull_s(m, j)
    slowest = max(pull_of.values(), default=0.0)
    found = cluster.F - link.last_word_s()
    filled = {q: found + cluster.C * rng.random() for q in goes}
    pulled = {q: pull_of[cluster.block[q]] for q in pulls}
    out.update(
        t_filled=max(filled.values(), default=found),
        moves=len(goes),
        pull=slowest,
        weights=slowest + cluster.R if vacant else 0.0,
        on=count,
        goes=goes,
        pulls=pulls,
        ready={q: t + pulled.get(q, 0.0) + cluster.R for q, t in filled.items()},
    )
    return out


def filled_written_s(prompt: int, decoded: int, stage: int = 1) -> float:
    """What the storage of a node that comes from another stage writes of the log it fills as its shard's weights load:
    the values a step takes (log.inputs), of the prompt's steps, each so many times the bytes as it has tokens, and of
    the steps decoded so far."""
    chunks = [min(replay.CHUNK, prompt - at) for at in range(0, prompt, replay.CHUNK)]
    return log.on_storage_s([tokens * b for tokens in chunks + [1] * decoded for b in log.inputs(stage)])


def bound(N: int, pulls: int) -> tuple[float, float]:
    """at the most, seconds: found and filled of N nodes; the weights in, so many shards pulled"""
    written = facts.profile()["shard_mb"] / facts.device()["storage_mbs"]
    found = link.settings()["failure_timeout_ms"] / 1e3 + 2 * link.gossip_spread_s(N)
    return found, pulls * link.pull_s(1) + written + link.load_s()


def quantile(v: Iterable[float], p: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def cell(cluster: Cluster, f: float, n: int = DRAWS, seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [r for r in (draw(cluster, f, rng) for _ in range(n)) if r["feasible"]]


def pulls_storing(k: int, f: float, c: int, n: int = DRAWS, seed: int = 1) -> tuple[float, float, float]:
    """Each node storing c shards, a share f of S k destroyed at random: of the feasible kill sets, the weights
    pulled (a block of m nodes left covers min(m, c) of its vacant shards; the rest come from outside and pull) and the
    slowest block's pull (link.pull_s of its storers and askers): the mean of the first, the median and nine in ten of
    the second."""
    cluster = Cluster(k, c)
    N, S = cluster.N, cluster.S
    X = round(f * N)
    B = cluster.block[-1] + 1
    size = [cluster.block.count(b) for b in range(B)]
    rng = random.Random(seed)
    pulls, times = [], []
    for _ in range(n):
        dead = set(rng.sample(range(N), X))
        m = [0] * B
        for x in range(N):
            if x not in dead:
                m[cluster.block[x % S]] += 1
        if min(m) == 0 or N - X < S:
            continue
        p = [max(0, size[b] - m[b]) for b in range(B)]
        pulls.append(sum(p))
        times.append(max((link.pull_s(m[b], p[b]) for b in range(B) if p[b]), default=0))
    return st.mean(pulls), st.median(times), quantile(times, 0.9)


def main() -> None:
    G, P, S = facts.layout()
    cluster = Cluster(5)
    facts.print_heading(f"{G} x {P}, each node storing {facts.SHARDS_PER_NODE}; seconds from the fault")
    facts.say("filled_one_s", f"{shard_lost.found_s():.2f}", "one shard with no node: another goes to it, on average")
    facts.say("filled_all_s", f"{cluster.F - link.last_word_s() + cluster.C:.2f}", "many: the last")
    assert f"{shard_lost.found_s():.2f}" == f"{facts.plan().numbers['find_s']:.2f}"
    for short in (1, 4, 8, 16):  # a block left with fewer nodes than it has shards: so many come from outside and pull
        m = facts.SHARDS_PER_NODE - short
        facts.say(
            f"pull_short_{short}_s", f"{link.pull_s(m, short):.0f}", f"a block left with {m} storers, {short} pulling"
        )
    facts.say("read_s", f"{cluster.R:.2f}")
    for prompt, decoded in ((18, 13), (512, 6)):  # (the steps a request of that prompt has made 100 s in)
        written = filled_written_s(prompt, decoded)
        facts.say(
            f"filled_written_{prompt}_s", f"{written:.2f}", f"the log filled meanwhile, {decoded} decoded: written"
        )
        facts.say(f"read_filling_{prompt}_s", f"{cluster.R + written:.2f}", "... the weights in")
    for N in (S, S * 5):
        facts.say(f"filled_bound_{N}_s", f"{bound(N, 1)[0]:.1f}", "found and filled at the most")
    facts.say("weights_bound_one_s", f"{bound(S, 1)[1]:.0f}", "a shard pulled, written and read at the most")
    facts.print_heading("320 shards: k nodes a shard, a share f destroyed; medians and nine in ten of the feasible")
    for k, f in [(k, f) for k, fs in CELLS.items() for f in fs]:
        cluster = Cluster(k)
        X = int(f * cluster.N + 0.5)
        rs = cell(cluster, f)
        middle = lambda v: f"{st.median(v):.0f},{quantile(v, 0.9):.0f}"
        key = f"k{k}_f{round(f * 100)}"
        facts.say(f"{key}_finish", f"{facts.odds(cluster.N, facts.SHARDS_PER_NODE, X):.2f}")
        facts.say(f"{key}_moved", f"{st.median(r['moves'] for r in rs):.0f}")
        facts.say(f"{key}_pulled", f"{st.mean(len(r['pulls']) for r in rs):.1f}", "of them pull their weights, mean")
        ready = [r["t_filled"] + r["weights"] if r["moves"] else 0 for r in rs]
        facts.say(f"{key}_ready_s", middle(ready), "all ready")
    facts.print_heading(f"{S * 5} nodes, three quarters destroyed, each storing c shards")
    for c in (5, 8, 16, 32):
        max_killed_count = facts.max_killed(S * 5, c, 0.99)
        mean, med, p90 = pulls_storing(5, 0.75, c)
        facts.say(f"c{c}_most_killed_99", f"{max_killed_count / (S * 5) * 100:.1f}%")
        facts.say(f"c{c}_pulls_mean", f"{mean:.1f}")
        facts.say(f"c{c}_pull_s", f"{med:.0f},{p90:.0f}", "the slowest block's pull: median, nine in ten")


if __name__ == "__main__":
    main()
