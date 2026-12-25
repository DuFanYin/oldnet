"""Recovery: a share f of the nodes destroyed at once, how long until the next token, segment by segment (every
optimization off, the core).

  1   settled, the coordinator there: a round of polls, the last asked of those destroyed F unanswered, the next
      decision: F / 2 + F + [0, T]; one shard lost, on average F + F / 4 + T / 2
  1'  the coordinator destroyed: taken as absent, the first node that can be spared takes the role (F + [0, 2T], a
      timeout more when one of the four before it in the order is destroyed and it never asked it), then a round
  2   assigned: every empty shard in one decision, a node that stores it first
  4   the weights pulled: of a block of c shards left with m storers, the c - m nodes from outside ask those m: the
      most over the blocks of (c - m) D(m) (link.py)
  5   the weights read of the storage: R
  7   the last stage hears where every node that moved is: the coordinator tells 8 a datagram and the window goes on by
      one a round (F / 2): t_assign + (M - 8) F / 2 + [-1, 4] s, M the nodes not at home, counted from the start
  4 and 7 go side by side from the assignment: the later of the two, not their sum.

The kill sets and who takes the role are drawn (draw); a block's nodes left are exact (survival.py).
"""

import math
import random
import statistics as st

from . import facts, link, survival

DRAWS = 400  # kill sets a cell, drawn of a fixed seed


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
        s.R, s.D1 = link.load_s(), link.pull_one_s(link.shard_bytes())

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
    pull (the slowest block's) and the weights in (pull and read)."""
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
        if not stores:
            pulls.setdefault(w.block[q], []).append(q)
    pull, worst = 0.0, None
    for b, qs in pulls.items():
        t = len(qs) * w.D1 * link.rho(left[b])
        if t > pull:
            pull, worst = t, (left[b], len(qs))
    out.update(t_assign=t_assign, moves=len(used), pull=pull, worst=worst, weights=pull + w.R if vacant else 0.0)
    return out


def q_(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def cell(w, f, n=DRAWS, seed=7):
    rng = random.Random(seed)
    return [r for r in (draw(w, f, rng) for _ in range(n)) if r["feasible"]]


def heard(w, r, per_round=1):
    """when the last stage has heard of every node that moved: the window goes on by per_round a round"""
    return r["t_assign"] + (max(0, math.ceil((r["moves"] - 8) / per_round)) * w.F / 2 + w.F / 2 if r["moves"] else 0)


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
    D1, rng = link.pull_one_s(link.shard_bytes()), random.Random(seed)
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
        times.append(max((p[b] * link.rho(m[b]) * D1 for b in range(B) if p[b]), default=0))
    return st.mean(pulls), st.median(times), q_(times, 0.9)


def main():
    G, P, S = facts.layout()
    w = World(5)
    F, T = w.F, w.T
    facts.head(f"{G} x {P}, each node storing {facts.STORE}; every optimization off; seconds from the fault")
    facts.say("settle_s", f"{F / 2 + F:.0f}-{F / 2 + F + T:.0f}", "the coordinator there")
    facts.say("settle_one_shard_s", f"{F + F / 4 + T / 2:.1f}", "one shard lost, on average")
    assert f"{F + F / 4 + T / 2:.2f}" == f"{facts.plan().numbers['find_s']:.2f}"
    D1 = w.D1
    facts.say("pull_one_s", f"{D1:.1f}")
    for m in (1, 2, 3, 4):
        facts.say(f"pull_left_{m}_s", f"{(facts.STORE - m) * D1 * link.rho(m):.0f}", f"a block left with {m} storers")
    facts.say("read_s", f"{w.R:.2f}")
    facts.say(
        "pull_left_1_no_wait_s",
        f"{(facts.STORE - 1) * link.on_link_s(link.shard_bytes()):.0f}",
        "a giver not waiting 4 A to read the next range: its link alone",
    )
    for M in (20, 37, 76):
        facts.say(f"heard_M{M}_s", f"{(M - 8) * F / 2:.0f}", f"from the assignment, {M} not at home: (M - 8) F / 2")
    facts.head("320 shards: k nodes a shard, a share f destroyed; medians and nine in ten of the feasible")
    for k, f in ((2, 0.25), (2, 0.48), (3, 0.50), (3, 0.65), (4, 0.50), (4, 0.65), (5, 0.50), (5, 0.65), (5, 0.75)):
        w = World(k)
        X = int(f * w.N + 0.5)
        rs = cell(w, f)
        lo = [r["t_assign"] + 0.05 + r["weights"] for r in rs]
        he = [heard(w, r) for r in rs]
        la = [max(a, b) for a, b in zip(lo, he, strict=True)]
        m = lambda v: f"{st.median(v):.0f},{q_(v, 0.9):.0f}"  # noqa: E731
        key = f"k{k}_f{round(f * 100)}"
        facts.say(f"{key}_finish", f"{facts.odds(w.N, facts.STORE, X):.2f}")
        facts.say(f"{key}_moved", f"{st.median(r['moves'] for r in rs):.0f}")
        facts.say(f"{key}_worst_block", "/".join(f"{x:.2f}" for x in survival.worst_block(w.N, facts.STORE, X)))
        facts.say(f"{key}_loaded_s", m(lo), "the weights all in")
        facts.say(f"{key}_heard_s", m(he), "the last stage heard of all that moved")
        facts.say(f"{key}_later_s", m(la))
        if k == 5 and f >= 0.65:  # what each fix leaves: the storers' links all in use; the window on by 8 a round
            shard = link.on_link_s(link.shard_bytes())
            full = [
                r["t_assign"]
                + 0.05
                + (r["worst"][1] * shard / r["worst"][0] if r["pull"] else 0)
                + (w.R if r["moves"] else 0)
                for r in rs
            ]
            by8 = [heard(w, r, 8) for r in rs]
            facts.say(f"{key}_later_pull_fixed_s", f"{st.median(max(a, b) for a, b in zip(full, he, strict=True)):.0f}")
            facts.say(f"{key}_later_names_fixed_s", f"{st.median(max(a, b) for a, b in zip(lo, by8, strict=True)):.0f}")
            facts.say(
                f"{key}_later_both_fixed_s", f"{st.median(max(a, b) for a, b in zip(full, by8, strict=True)):.0f}"
            )
    facts.head(f"{S * 5 + 1} nodes, three quarters destroyed, each storing c shards")
    for c in (5, 8, 16, 32):
        most = facts.most(S * 5 + 1, c, 0.99)
        mean, med, p90 = pulls_storing(5, 0.75, c)
        facts.say(f"c{c}_most_killed_99", f"{most / (S * 5 + 1) * 100:.1f}%")
        facts.say(f"c{c}_pulls_mean", f"{mean:.1f}")
        facts.say(f"c{c}_pull_s", f"{med:.0f},{p90:.0f}", "the slowest block's pull: median, nine in ten")


if __name__ == "__main__":
    main()
