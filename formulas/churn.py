"""Churn: nodes that keep leaving and coming back (each up for A on average, off for B, its storage kept): how fast a
request goes, and when it cannot.

Two conditions. The static one: enough nodes there at once (at least S + 1 of the M left, u = B / (A + B) of them off,
binomially). The dynamic one: a request goes when every shard has a node whose KV cache is where the request is. The
shards emptied come about as a Poisson stream of rate L, each stopping the request for D on average, so it goes
e^(-L D) of the time (an infinite-server queue's chance of none in service). D grows with the request: whoever comes on
the shard computes every step again of its log.

  L, many spares   S sum_j P(home left j) j (1 - u) u^(j - 1) / A   (a shard of j nodes loses its last)
  L, few spares    (S - spare) / A, spare = M (1 - u) - S - 1
  D(n)             found and filled (F + C / 2), the weights read, and pulled where few store a block, n steps replayed
                   at t_r, less half a token
  n tokens         t e^(L D0) (e^(L t_r n) - 1) / (L t_r)
  back             T = (R + p t_r) / (1 - t_r / t): a node back catches up with a request that goes on at step p
  ... D(p)               found and filled (shard_lost.found_s), the weights read, and pulled where few store a block,
                         p steps replayed at t_r, less half a token

drawn: the same rules one leaving after another (run), for what the closed form takes apart: the pulls, nodes back
before their shard is filled by another, a coordinator lost (a node to spare takes the role), too few nodes for a while.
"""

import heapq
import math
import random
import statistics as st
import sys
from multiprocessing import Pool

from . import facts, link, replay, shard_lost, survival, token_time

HOUR, MINUTE = 3600, 60
PULL_S = 9.0  # what the pulls add to a stop on average where nodes to spare are few: of the runs drawn below
TOKENS = 2048
GIVEN_UP = 6  # a request not done in so many times what it takes with nobody gone is given up


def binom_least(n, p, m):
    """P(at least m of n), each with p"""
    if m <= 0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(
        1.0,
        sum(
            math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
            for i in range(m, n + 1)
        ),
    )


def closed(k, X, A, B, token_s, n=TOKENS, snapshot=0):
    """Of S k + 1 nodes, X destroyed: u; the odds of enough nodes; shards emptied a second; a stop's length at the
    request's first step; the pace over n tokens. snapshot: had whoever comes on a shard a snapshot of its KV cache
    every so many steps, it would replay half as many on average, however long the request"""
    G, P, S = facts.layout()
    N, M, u = S * k + 1, S * k + 1 - X, B / (A + B)
    enough = binom_least(M, 1 - u, S + 1)
    left = [math.comb(k, j) * math.comb(N - k, M - j) / math.comb(N, M) for j in range(k + 1)]
    rate = S * (left[0] + sum(left[j] * j * (1 - u) * u ** (j - 1) for j in range(1, k + 1))) / A
    spare = M * (1 - u) - 1 - S
    rate = max(rate, (S - max(spare, 0)) / A)
    D0 = shard_lost.found_s() + link.load_s() + (PULL_S if spare < S / 2 else 0) - token_s / 2
    x = rate * replay.mean_step_s() * n
    slow = math.exp(min(50, rate * D0)) * (math.expm1(min(x, 600)) / x if x > 1e-9 else 1)
    if snapshot:
        slow = math.exp(min(50, rate * (D0 + snapshot / 2 * replay.mean_step_s())))
    return u, enough, rate, D0, enough / slow


# ---- drawn, one leaving after another


class World:
    """a layout and its times, seconds: `token` with nobody gone, R a shard's weights read, step one replayed; F, T
    and C as in link"""

    def __init__(s, S, k, spares, token, R, step, pull, F=4.0, T=1.0, C=0.25, c=facts.STORE):
        s.S, s.N, s.token, s.R, s.step, s.pull, s.F, s.T, s.C = S, S * k + spares, token, R, step, pull, F, T, C
        cut = survival.block_starts(S, c)
        s.block = [b for b in range(len(cut) - 1) for _ in range(cut[b], cut[b + 1])]


def target(k, token=token_time.MEASURED_DEFAULT_S):
    s = link.settings()
    F, T = s["failure_timeout_ms"] / 1e3, s["poll_ms"] / 1e3
    return World(facts.layout()[2], k, 1, token, link.load_s(), replay.mean_step_s(), link.pull_s, F, T, link.meet_s())


def schedule(nodes, A, B, horizon, rng, start=0.0, steady=False):
    """leavings and returns, (leaves, node, returns) in time order. Every node up at `start`, or (steady) as they are
    found at any time: some off"""
    out = []
    for n in nodes:
        t = start
        if steady and rng.random() < B / (A + B):
            t += rng.expovariate(1 / B)
            out.append((start, n, t))
        while (t := t + rng.expovariate(1 / A)) <= horizon:
            off = rng.expovariate(1 / B)
            out.append((t, n, t + off))
            t += off
    return sorted(out)


class Run:
    """one request of `tokens` tokens from `begin` on, over the nodes there; .end (None: not by the horizon)"""

    def __init__(s, w, nodes, leavings, tokens, rng, horizon, begin=0.0):
        s.w, s.rng, s.tokens, s.horizon = w, rng, tokens, horizon
        s.up = set(nodes)
        s.on = [set() for _ in range(w.S)]
        # a node's shard; whether its KV cache is where the request is; when its weights are in
        s.at, s.live, s.weights = {}, {}, {}
        s.version = dict.fromkeys(nodes, 0)
        s.extra = {n: set() for n in nodes}  # shards pulled: in the storage from then on
        s.waits = {}  # a node on a shard no node there stores
        s.short = set()  # shards known empty that there was no node to spare for
        s.pulling = []  # (block, until)
        s.q, s.seq, s.now, s.step, s.end = [], 0, begin, 0.0, None
        s.emptied = s.stops = s.pulls = 0
        s.pull_s = 0.0
        s.stopped = s.longest = 0.0
        s.since = None
        s.role = max(nodes)
        for n in nodes:
            if n != s.role:
                s.place(n, n % w.S, True)
        for x in range(w.S):  # what the destruction emptied, filled before the request
            if not s.on[x]:
                n = s.pick(x)
                if n is None:
                    raise ValueError("no node to spare")
                s.leave(n)
                s.extra[n].add(x)
                s.place(n, x, True)
        s.dead = set()
        for t, n, back in leavings:
            s.push(t, s.off, n)
            s.push(back, s.back, n)
        s.push(horizon, None)
        while s.q and s.end is None:
            t, _, f, a = heapq.heappop(s.q)
            s.advance(min(t, horizon))
            if s.end is None and f is None:
                break
            if s.end is None:
                f(*a)
                s.judge()

    def push(s, t, f, *a):
        s.seq += 1
        heapq.heappush(s.q, (t, s.seq, f, a))

    def advance(s, t):
        if s.since is None:
            left = (s.tokens - s.step) * s.w.token
            if s.now + left <= t:
                s.end = s.now + left
                t = s.end
            s.step += (t - s.now) / s.w.token
        s.now = t

    def judge(s):
        """the request stops when a shard has no node with its KV cache, and goes on when each has"""
        if s.dead and s.since is None:
            s.since = s.now
            s.stops += 1
        elif not s.dead and s.since is not None:
            s.stopped += s.now - s.since
            s.longest = max(s.longest, s.now - s.since)
            s.since = None

    def look(s, x):
        if any(s.live[n] for n in s.on[x]):
            s.dead.discard(x)
        else:
            s.dead.add(x)

    def stores(s, n, x):
        return s.w.block[n % s.w.S] == s.w.block[x] or x in s.extra[n]

    def place(s, n, x, live=False):
        s.on[x].add(n)
        s.at[n] = x
        s.live[n] = live

    def leave(s, n):
        s.version[n] += 1
        s.waits.pop(n, None)
        x = s.at.pop(n, None)
        if x is not None:
            s.on[x].discard(n)
            s.live[n] = False
        return x

    def pick(s, x):
        """a node that can be spared: of a shard with another whose id is lower; one that stores x first"""
        can = sorted(n for y in s.on if len(y) > 1 for n in sorted(y)[1:])
        return next((n for n in can if s.stores(n, x)), can[0] if can else None)

    def computes(s, n, at):
        """n's weights in at `at`: when it has replayed what the request has done, going on or not"""
        s.weights[n] = at
        s.push(max(at, s.now), s.replays, n, s.version[n])

    def replays(s, n, version):
        if version != s.version[n] or n not in s.up:
            return
        behind = s.step - max(0.0, s.now - s.weights[n]) / s.w.step
        if behind <= 1:
            s.live[n] = True
            s.look(s.at[n])
            return
        rest = behind * s.w.step / (1 if s.since is not None else 1 - s.w.step / s.w.token)
        s.push(s.now + max(rest, s.w.step), s.replays, n, version)

    def begin(s, n, x):
        s.place(n, x)
        if s.stores(n, x):
            s.computes(n, s.now + s.w.R)
            return
        m = sum(1 for y in s.up if s.stores(y, x))
        if not m:
            s.waits[n] = x
            return
        s.pulling = [p for p in s.pulling if p[1] > s.now]
        j = 1 + sum(p[0] == s.w.block[x] for p in s.pulling)
        done = s.now + s.w.pull(m, j)
        s.pulling.append((s.w.block[x], done))
        s.pulls += 1
        s.pull_s += done - s.now
        s.push(done, s.pulled, n, s.version[n], x)
        s.computes(n, done + s.w.R)

    def pulled(s, n, version, x):
        if version == s.version[n]:
            s.extra[n].add(x)

    def empty(s, x):
        """x known empty by all F from now, and filled by another at its next meeting period"""
        s.push(s.now + s.w.F + s.rng.random() * s.w.C, s.fill, x)

    def off(s, n):
        if n not in s.up:
            return
        s.up.discard(n)
        if n == s.role:
            s.role = None
            s.push(s.now + s.w.F + 2 * s.w.T * s.rng.random(), s.take)
            return
        x = s.leave(n)
        if x is None:
            return
        s.look(x)
            s.push(s.now + s.w.F - link.last_word_s(), s.known, x)
        """x is known by all to have no node, F after the last word of its last"""
        if not s.on[x]:
            s.emptied += 1
            s.empty(x)

    def back(s, n):
        s.up.add(n)
        x = n % s.w.S
        s.place(n, x)
        s.computes(n, s.now + s.w.R)
        for y, z in list(s.waits.items()):
            if s.stores(n, z):
                s.leave(y)
                s.begin(y, z)
        for y in s.short:
            s.push(s.now + s.rng.random() * s.w.C, s.fill, y)
        s.short.clear()

    def take(s):
        can = [n for y in s.on if len(y) > 1 for n in sorted(y)[1:]]
        if s.role is None and can:
            s.role = max(can)
            x = s.leave(s.role)
            s.look(x)
        elif s.role is None:
            s.push(s.now + s.w.T, s.take)

    def fill(s, x):
        if s.on[x]:
            return
        n = s.pick(x)
        if n is None:
            s.short.add(x)
            return
        y = s.leave(n)
        s.look(y)
        s.begin(n, x)
        s.look(x)


def drawn(k, X, A, B, token, seed, tokens=TOKENS):
    """one draw: X of the nodes destroyed, the request begun with every shard filled; its pace against nobody gone, its
    longest stop, shards emptied an hour, whether done"""
    rng = random.Random(seed)
    w = target(k, token)
    horizon = GIVEN_UP * tokens * token
    while True:
        nodes = sorted(rng.sample(range(w.N), w.N - X))
        homes = {w.block[n % w.S] for n in nodes}
        if len(nodes) > w.S and len(homes) == len(set(w.block)):
            break
    r = Run(w, nodes, schedule(nodes, A, B, horizon, rng, steady=True), tokens, rng, horizon)
    took = r.end if r.end is not None else horizon
    longest = max(r.longest, horizon - r.since if r.since is not None and r.end is None else 0)
    return r.step * token / took, longest, r.emptied / took * HOUR, r.end is not None, r.pull_s, r.emptied


# (k, destroyed, up, off): the write-up's cells
WHOLE = [(1, 0, 24, 1 / 6), (2, 0, 2, 1 / 12), (2, 0, 24, 1), (3, 0, 2, 1 / 12), (5, 0, 2, 1 / 12), (5, 0, 2, 2)]
HALF = [(5, 800, 1, 1 / 12), (5, 800, 5, 1 / 2), (5, 800, 24, 1)]
MOST = [
    (5, 1200, a, b)
    for a, b in (
        (0.5, 1 / 30),
        (1, 1 / 12),
        (2, 1 / 12),
        (5, 1 / 2),
        (10, 1 / 2),
        (10, 2),
        (24, 1 / 6),
        (24, 1),
        (72, 1),
        (168, 1),
    )
]
CORE = [
    (k, x, a, b)
    for k, x in ((2, 0), (3, 0), (5, 0), (5, 800), (5, 1200))
    for a, b in ((24, 1), (10, 1 / 2), (5, 1 / 2))
]
# volunteers' computers, SETI@home 2007 - 2009 (Javadi et al., table 5): hours on, hours off, by kind of host
VOLUNTEERS = [
    (5, x, a, b)
    for x in (0, 800, 1200)
    for a, b in ((90.22, 17.42), (51.73, 11.40), (30.54, 11.93), (15.58, 11.87), (4.62, 13.19))
]


def cell(a):
    what, (k, X, up, off), token, seed = a
    M, u = facts.layout()[2] * k + 1 - X, off / (up + off)
    if binom_least(M, 1 - u, facts.layout()[2] + 1) < 0.5:
        return what, (k, X, up, off), None
    return what, (k, X, up, off), drawn(k, X, up * HOUR, off * HOUR, token, seed)


def tables(draws=16, jobs=8):
    t, core = token_time.MEASURED_DEFAULT_S, token_time.MEASURED_CORE_S
    work = [("default", c, t) for c in WHOLE + HALF + MOST + VOLUNTEERS] + [("core", c, core) for c in CORE]
    got = {}
    with Pool(jobs) as pool:
        for what, c, r in pool.imap_unordered(cell, [(w, c, t, 100 + i) for w, c, t in work for i in range(draws)]):
            got.setdefault((what, c), []).append(r)
    for what, c, token in work:
        (k, X, up, off), rs = c, got[what, c]
        key = f"drawn_{what}_{facts.layout()[2] * k + 1 - X}{'_left' if X else ''}_up{up:.3g}h_off{off * 60:.0f}m"
        if None in rs:
            facts.say(key, "too_few")
            continue
        pace = st.median(r[0] for r in rs)
        hours, done = TOKENS * token / HOUR, sum(r[3] for r in rs)
        longest, emptied = (st.median(r[i] for r in rs) for i in (1, 2))
        of = closed(k, X, up * HOUR, off * HOUR, token)[4]
        facts.say(
            key,
            f"{pace:.2f},{hours / pace:.1f}h,{longest / 60:.1f}min,{emptied:.1f}",
            f"the pace, hours of {TOKENS} tokens, the longest stop, shards emptied an hour; {done} of {len(rs)} done; "
            f"the closed form's pace {of:.2f}",
        )


def main():
    G, P, S = facts.layout()
    t = token_time.MEASURED_DEFAULT_S
    facts.head(f"{S} shards, each node storing {facts.STORE}; a token {t} s (measured)")
    for M in (S * 5 // 4 + 1, S * 2 + 1, S * 5 // 2 + 1, S * 3 + 1, S * 5 + 1):
        u = 0.0
        while u < 0.95 and binom_least(M, 1 - u - 0.001, S + 1) >= 0.99:
            u += 0.001
        facts.say(f"off_most_99_{M}", f"{100 * u:.1f}%", f"of {M} left, off at once with {S + 1} there 99% of the time")
    for X in (S * 5 // 2, S * 15 // 4):
        out = []
        for want in (0.5, 0.1, 0.01):
            lo, hi = 0.02, 200.0
            for _ in range(60):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if closed(5, X, mid * HOUR, 5 * MINUTE, t)[4] < want else (lo, mid)
            out.append(f"{hi:.2f}")
        facts.say(f"pace_half_tenth_hundredth_{S * 5 + 1 - X}_h", ",".join(out), "the mean time up, off 5 minutes")
    for k, X, up in ((5, S * 15 // 4, 10), (5, S * 15 // 4, 24), (5, S * 5 // 2, 5)):
        now, cut = (closed(k, X, up * HOUR, (HOUR if up == 24 else HOUR / 2), t, snapshot=e)[4] for e in (0, 128))
        key = f"snapshot_128_{S * k + 1 - X}_left_up{up}h"
        facts.say(key, f"{now:.2f},{cut:.2f}", "the pace as it is; with a snapshot every 128 steps")
    tables()


if __name__ == "__main__":
    if sys.argv[1:]:  # draws: a longer look than the write-up's
        tables(int(sys.argv[1]))
    else:
        main()
