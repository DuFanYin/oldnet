"""Recovery: a share f of the nodes destroyed at once, how long until the next token, segment by segment.

  1   gone: every node takes those destroyed as failed, F after the last word of each (link.last_word_s old as they
      went), whoever they are and however many
  2   filled: each node works out the same matching of the nodes to spare to the shards with no node, once a gossip
      period C, and goes if it is matched: a shard on average after C / 2, the last of v after C v / (v + 1). First go
      those that store the shard, then any
  3   the weights pulled: of a block of c shards left with m storers, the c - m nodes from outside ask those m: the
      most over the blocks of D(m, c - m) (link.pull_s)
  4   the weights read of the storage: R
  5   the token under way: past the stage of the last shard to be ready, that shard's rows of the head are all it waits
      for; not there yet, that shard's replay and the stages from there on (shard_lost.later_s)

The kill sets and who goes where are drawn (draw); a block's nodes left are exact (survival.py).

These are the times to expect. The most a recovery is let take is reckoned apart (bound): found, F and what is said
twice told to all; the weights, each shard of those pulled one after another of one node, written and read.
"""

import random
import statistics as st

from . import facts, link, shard_lost, survival

DRAWS = 400  # kill sets a cell, drawn of a fixed seed
CELLS = {
    2: (0.25, 0.48),
    3: (0.50, 0.65),
    4: (0.50, 0.65),
    5: (0.25, 0.50, 0.65, 0.75),
}  # nodes a shard: shares destroyed


class World:
    def __init__(s, k, c=facts.SHARDS_PER_NODE):
        s.G, s.P, s.S = facts.layout()
        s.N = s.S * k
        starts = survival.block_starts(s.S, c)
        s.block = [b for b in range(len(starts) - 1) for _ in range(starts[b], starts[b + 1])]
        s.F, s.C, s.R = link.settings()["failure_timeout_ms"] / 1e3, link.gossip_interval_s(), link.load_s()


def draw(w, f, rng):
    """One kill set: feasible; when the last shard is filled (t_filled, from the fault), how many move, the weights'
    pull (the slowest block's) and the weights in (pull and read), how many nodes compute each shard then."""
    N, S = w.N, w.S
    dead = set(rng.sample(range(N), int(f * N + 0.5)))
    alive = [n for n in range(N) if n not in dead]
    left = [0] * (w.block[-1] + 1)  # by block, the nodes that store it
    for n in alive:
        left[w.block[n % S]] += 1
    out = {"feasible": len(alive) >= S and min(left) >= 1}
    if not out["feasible"]:
        return out
    on = [[] for _ in range(S)]
    for n in alive:
        on[n % S].append(n)
    vacant = [q for q in range(S) if not on[q]]
    # each shard's lowest node stays. The matching takes the pairs in one order, those first whose node stores the
    # shard, by a hash among them: at random here
    spare = [n for xs in on for n in xs[1:]]
    rng.shuffle(spare)
    of_block = [[n for n in spare if w.block[n % S] == b] for b in range(len(left))] if vacant else []
    rng.shuffle(vacant)
    goes = {q: of_block[w.block[q]].pop() for q in vacant if of_block[w.block[q]]}
    gone_to = set(goes.values())
    others = [n for n in spare if n not in gone_to]
    pulls = [q for q in vacant if q not in goes]
    goes |= dict(zip(pulls, others, strict=False))
    count = [len(xs) for xs in on]
    for q, n in goes.items():
        count[n % S] -= 1
        count[q] += 1
    slowest = (0.0, None)
    for b in {w.block[q] for q in pulls}:
        m, j = left[b], sum(w.block[q] == b for q in pulls)
        slowest = max(slowest, (link.pull_s(m, j), (m, j)))
    out.update(
        t_filled=w.F - link.last_word_s() + w.C * max((rng.random() for _ in goes), default=0),
        moves=len(goes),
        pull=slowest[0],
        worst=slowest[1],
        weights=slowest[0] + w.R if vacant else 0.0,
        on=count,
    )
    return out


def bound(N, pulls):
    """at the most, seconds: found and filled of N nodes; the weights in, so many shards pulled"""
    written = facts.profile()["shard_mb"] / facts.device()["storage_mbs"]
    found = link.settings()["failure_timeout_ms"] / 1e3 + 2 * link.gossip_spread_s(N)
    return found, pulls * link.pull_s(1) + written + link.load_s()


def quantile(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def cell(w, f, n=DRAWS, seed=7):
    rng = random.Random(seed)
    return [r for r in (draw(w, f, rng) for _ in range(n)) if r["feasible"]]


def pulls_storing(k, f, c, n=DRAWS, seed=1):
    """Each node storing c shards, a share f of S k destroyed at random: of the feasible kill sets, the weights
    pulled (a block of m nodes left covers min(m, c) of its vacant shards; the rest come from outside and pull) and the
    slowest block's pull: the mean of the first, the median and nine in ten of the second."""
    G, P, S = facts.layout()
    N = S * k
    X = round(f * N)
    starts = survival.block_starts(S, c)
    B = len(starts) - 1
    block_of = [b for b in range(B) for _ in range(starts[b], starts[b + 1])]
    size = [starts[b + 1] - starts[b] for b in range(B)]
    rng = random.Random(seed)
    pulls, times = [], []
    for _ in range(n):
        dead = set(rng.sample(range(N), X))
        m = [0] * B
        for x in range(N):
            if x not in dead:
                m[block_of[x % S]] += 1
        if min(m) == 0 or N - X < S:
            continue
        p = [max(0, size[b] - m[b]) for b in range(B)]
        pulls.append(sum(p))
        times.append(max((link.pull_s(m[b], p[b]) for b in range(B) if p[b]), default=0))
    return st.mean(pulls), st.median(times), quantile(times, 0.9)


def main():
    G, P, S = facts.layout()
    w = World(5)
    facts.print_heading(f"{G} x {P}, each node storing {facts.SHARDS_PER_NODE}; seconds from the fault")
    facts.say("filled_one_s", f"{shard_lost.found_s():.2f}", "one shard with no node: another goes to it, on average")
    facts.say("filled_all_s", f"{w.F - link.last_word_s() + w.C:.2f}", "many: the last")
    assert f"{shard_lost.found_s():.2f}" == f"{facts.plan().numbers['find_s']:.2f}"
    for m in (1, 2, 3, 4):
        j = facts.SHARDS_PER_NODE - m
        facts.say(f"pull_left_{m}_s", f"{link.pull_s(m, j):.0f}", f"a block left with {m} storers, {j} pulling")
    facts.say("read_s", f"{w.R:.2f}")
    for N in (S, S * 5):
        facts.say(f"filled_bound_{N}_s", f"{bound(N, 1)[0]:.1f}", "found and filled at the most")
    facts.say("weights_bound_one_s", f"{bound(S, 1)[1]:.0f}", "a shard pulled, written and read at the most")
    facts.print_heading("320 shards: k nodes a shard, a share f destroyed; medians and nine in ten of the feasible")
    for k, f in [(k, f) for k, fs in CELLS.items() for f in fs]:
        w = World(k)
        X = int(f * w.N + 0.5)
        rs = cell(w, f)
        m = lambda v: f"{st.median(v):.0f},{quantile(v, 0.9):.0f}"  # noqa: E731
        key = f"k{k}_f{round(f * 100)}"
        facts.say(f"{key}_finish", f"{facts.odds(w.N, facts.SHARDS_PER_NODE, X):.2f}")
        facts.say(f"{key}_moved", f"{st.median(r['moves'] for r in rs):.0f}")
        worst_block = survival.worst_block(w.N, facts.SHARDS_PER_NODE, X)
        facts.say(f"{key}_worst_block", "/".join(f"{x:.2f}" for x in worst_block))
        ready = [r["t_filled"] + r["weights"] if r["moves"] else 0 for r in rs]
        facts.say(f"{key}_ready_s", m(ready), "all ready")
    facts.print_heading(f"{S * 5} nodes, three quarters destroyed, each storing c shards")
    for c in (5, 8, 16, 32):
        max_killed_count = facts.max_killed(S * 5, c, 0.99)
        mean, med, p90 = pulls_storing(5, 0.75, c)
        facts.say(f"c{c}_most_killed_99", f"{max_killed_count / (S * 5) * 100:.1f}%")
        facts.say(f"c{c}_pulls_mean", f"{mean:.1f}")
        facts.say(f"c{c}_pull_s", f"{med:.0f},{p90:.0f}", "the slowest block's pull: median, nine in ten")


if __name__ == "__main__":
    main()
