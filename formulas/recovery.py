"""Recovery: a share f of the nodes destroyed at once, how long until the next token, segment by segment.

  1   settled, the coordinator there: a round of polls, the last asked of those destroyed F unanswered, the next
      decision: F / 2 + F + [0, T]; one shard lost, on average F + F / 4 + T / 2
  1'  the coordinator destroyed: taken as absent, the first node that can be spared takes the role (F + [0, 2T], a
      timeout more when one of the four before it in the order is destroyed and it never asked it), then a round
  2   assigned: every empty shard in one decision, a node that stores it first
  3   the weights pulled: of a block of c shards left with m storers, the c - m nodes from outside ask those m: the
      most over the blocks of D(m, c - m) (link.pull_s)
  4   the weights read of the storage: R
  5   the token under way: past the stage of the last shard to be ready, that shard's rows of the head are all it waits
      for; not there yet, that shard's replay and the stages from there on (shard_lost.later_s)

The kill sets and who takes the role are drawn (draw); a block's nodes left are exact (survival.py).
"""

import math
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
    def __init__(s, k, c=facts.STORE):
        s.G, s.P, s.S = facts.layout()
        s.k = k
        s.N = s.S * k + 1
        s.c0 = s.N - 1  # the coordinator at the start: the last node
        st_ = survival.block_starts(s.S, c)
        s.block = [b for b in range(len(st_) - 1) for _ in range(st_[b], st_[b + 1])]
        s.B = len(st_) - 1
        s.width = [st_[b + 1] - st_[b] for b in range(s.B)]
        s.of_block = [[] for _ in range(s.B)]
        for n in range(s.N):
            s.of_block[s.block[n % s.S]].append(n)
        st_set = link.settings()
        s.F, s.T, s.tick = st_set["failure_timeout_ms"] / 1e3, st_set["poll_ms"] / 1e3, st_set["tick_ms"] / 1e3
        s.R = link.load_s()

    def stage(s, x):
        return x % s.S // s.P

    def asks(s, x):
        """the stages whose nodes x asks for values: its own, the one before, the last; a last-stage node, those of its
        rank for the head's parts"""
        g = s.stage(x)
        o = {g, max(g - 1, 0), s.G - 1}
        if g == s.G - 1:
            o |= set(range(x % s.P, s.G - 1, s.P))
        return o


def draw(w, f, rng):
    """One kill set: feasible; when the shards are assigned (t_assign, from the fault), how many move, the weights'
    pull (the slowest block's) and the weights in (pull and read), how many nodes compute each shard then."""
    N, S, F, T = w.N, w.S, w.F, w.T
    X = int(f * N + 0.5)
    dead = set(rng.sample(range(N), X))
    alive = [n for n in range(N) if n not in dead]
    al = set(alive)
    left = [sum(1 for n in b if n in al) for b in w.of_block]
    out = {"feasible": len(alive) >= S + 1 and min(left) >= 1}
    if not out["feasible"]:
        return out

    def tick(t, ph):
        return ph + math.ceil((t - ph) / T - 1e-9) * T

    def place(role):
        o = {}
        for x in alive:
            if x != role:
                o.setdefault(x % S, []).append(x)
        return o, {x for xs in o.values() for x in xs[1:]}

    role = w.c0 if w.c0 in al else None
    o, spare = place(role)
    if role is not None:
        last = F / 2 * max(rng.random() for _ in range(min(X, 200)))
        t_assign = tick(last + F + w.tick / 2, T * rng.random())
    else:
        best = None
        for x in alive:
            if x not in spare:
                continue
            preds = range(x + 1, min(N, x + 5))
            if any(y in al and y in spare for y in preds):
                continue
            p, near = T * rng.random(), w.asks(x)
            stale = tick(F / 2 * rng.random(), p)
            a_c = min(stale, rng.random() * (0.3 if rng.random() < 0.6 else 1.0)) if w.stage(w.c0) in near else stale
            t_c = tick(a_c + F, p)
            rest = [y for y in preds if y in dead and y != w.c0 and w.stage(y) not in near]
            t = t_c + (F + 2 * w.tick if rest else 0)
            if best is None or t < best[0]:
                best = (t, x, p)
        if best is None:
            best = (3 * F, max(spare), T * rng.random())
        t_role, role, p = best
        near = w.asks(role)
        asked = all(w.stage(y) in near for y in dead)
        t_assign = tick(t_role + (w.tick if asked else F + 2 * w.tick), p)
        o, spare = place(role)
    count = {q: len(xs) for q, xs in o.items()}
    vacant = [q for q in range(S) if not count.get(q)]
    # assigned as the coordinator does it: the shards in order; of the nodes that can be spared, of a shard that keeps
    # another, the first whose storage holds it, else the first
    cand = [x for x in alive if x != role and x in spare]
    used, pulls = set(), {}
    for q in vacant:
        pick = next((x for x in cand if x not in used and w.block[x % S] == w.block[q] and count[x % S] > 1), None)
        stores = pick is not None
        if pick is None:
            pick = next((x for x in cand if x not in used and count[x % S] > 1), None)
        if pick is None:
            continue
        used.add(pick)
        count[pick % S] -= 1
        count[q] = 1
        if not stores:
            pulls.setdefault(w.block[q], []).append(q)
    pull, worst = 0.0, None
    for b, qs in pulls.items():
        t = link.pull_s(left[b], len(qs))
        if t > pull:
            pull, worst = t, (left[b], len(qs))
    out.update(t_assign=t_assign, moves=len(used), pull=pull, worst=worst, weights=pull + w.R if vacant else 0.0)
    out["on"] = [count.get(q, 0) for q in range(S)]
    return out


def q_(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def cell(w, f, n=DRAWS, seed=7):
    rng = random.Random(seed)
    return [r for r in (draw(w, f, rng) for _ in range(n)) if r["feasible"]]


def pulls_storing(k, f, c, n=DRAWS, seed=1):
    """Each node storing c shards, a share f of S k + 1 destroyed at random: of the feasible kill sets, the weights
    pulled (a block of m nodes left covers min(m, c) of its empty shards; the rest come from outside and pull) and the
    slowest block's pull: the mean of the first, the median and nine in ten of the second."""
    G, P, S = facts.layout()
    N = S * k + 1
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
        if min(m) == 0 or N - X < S + 1:
            continue
        p = [max(0, size[b] - m[b]) for b in range(B)]
        pulls.append(sum(p))
        times.append(max((link.pull_s(m[b], p[b]) for b in range(B) if p[b]), default=0))
    return st.mean(pulls), st.median(times), q_(times, 0.9)


def main():
    G, P, S = facts.layout()
    w = World(5)
    F, T = w.F, w.T
    facts.head(f"{G} x {P}, each node storing {facts.STORE}; seconds from the fault")
    facts.say("settle_s", f"{F / 2 + F:.0f}-{F / 2 + F + T:.0f}", "the coordinator there")
    facts.say("settle_one_shard_s", f"{shard_lost.found_s():.1f}", "one shard lost, on average")
    assert f"{shard_lost.found_s():.2f}" == f"{facts.plan().numbers['find_s']:.2f}"
    for m in (1, 2, 3, 4):
        j = facts.STORE - m
        facts.say(f"pull_left_{m}_s", f"{link.pull_s(m, j):.0f}", f"a block left with {m} storers, {j} pulling")
    facts.say("read_s", f"{w.R:.2f}")
    facts.say(
        "pull_left_1_no_wait_s",
        f"{(facts.STORE - 1) * link.on_link_s(link.shard_bytes()):.0f}",
        "a giver not waiting 4 A to read the next range: its link alone",
    )
    facts.head("320 shards: k nodes a shard, a share f destroyed; medians and nine in ten of the feasible")
    for k, f in [(k, f) for k, fs in CELLS.items() for f in fs]:
        w = World(k)
        X = int(f * w.N + 0.5)
        rs = cell(w, f)
        m = lambda v: f"{st.median(v):.0f},{q_(v, 0.9):.0f}"  # noqa: E731
        key = f"k{k}_f{round(f * 100)}"
        facts.say(f"{key}_finish", f"{facts.odds(w.N, facts.STORE, X):.2f}")
        facts.say(f"{key}_moved", f"{st.median(r['moves'] for r in rs):.0f}")
        facts.say(f"{key}_worst_block", "/".join(f"{x:.2f}" for x in survival.worst_block(w.N, facts.STORE, X)))
        facts.say(f"{key}_assigned_s", m([r["t_assign"] for r in rs]))
        ready = [r["t_assign"] + shard_lost.ASSIGNED_S + r["weights"] if r["moves"] else 0 for r in rs]
        facts.say(f"{key}_ready_s", m(ready), "all ready")
    facts.head(f"{S * 5 + 1} nodes, three quarters destroyed, each storing c shards")
    for c in (5, 8, 16, 32):
        most = facts.most(S * 5 + 1, c, 0.99)
        mean, med, p90 = pulls_storing(5, 0.75, c)
        facts.say(f"c{c}_most_killed_99", f"{most / (S * 5 + 1) * 100:.1f}%")
        facts.say(f"c{c}_pulls_mean", f"{mean:.1f}")
        facts.say(f"c{c}_pull_s", f"{med:.0f},{p90:.0f}", "the slowest block's pull: median, nine in ten")


if __name__ == "__main__":
    main()
