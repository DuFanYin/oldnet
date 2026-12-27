"""Churn: nodes that keep leaving and coming back (each up for A on average, off for B, its storage kept): how fast a
request goes, and when it cannot.

Two conditions. The static one: enough nodes there at once (at least S of the M left, u = B / (A + B) of them off,
binomially). The dynamic one: a request goes when every shard has a node whose KV cache is where the request is. Its
stops come about as Poisson streams, each of rate L and of D on average, so it goes e^(-sum L D) of the time (an
infinite-server queue's chance of none in service). D grows with the request: whoever comes on a shard computes every
step again of its log.

  emptied, many spares   S sum_j P(home left j) j (1 - u) u^(j - 1) / A   (a shard of j nodes loses its last), over
                         1 - r: who fills it leaves its own shard with one less until it goes itself and comes back to
                         its home, and r of the time that one is emptied before
  ... few spares         (S - spare) / A, spare = M (1 - u) - S - 1
  ... D(p)               found and filled (shard_lost.found_s), the weights read, and pulled where few store a block,
                         p steps replayed at t_r, less half a token
  its last one that computes gone, another there still replaying: as emptied, with the time a node replays for off,
                         less those emptied; T(p) / 2
  back                   T(p) = (R + p t_r) / (1 - t_r / t): a node back catches up with a request that goes on
  a token                more than with nobody gone: shards with unlike numbers of nodes (after_loss), and a value late
                         as a node goes and as a node is in again (GO_S, READY_S)

drawn: the same rules one leaving after another (run), for what the closed form takes apart: the pulls, nodes back
before their shard is filled by another, too few nodes for a while.
"""

import functools
import heapq
import math
import random
import statistics as st
import sys
from multiprocessing import Pool

from . import after_loss, facts, link, recovery, replay, shard_lost, survival, token_time

HOUR, MINUTE = 3600, 60
PULL_S = 8.0  # what the pulls add to a stop on average where nodes to spare are few: of the runs drawn below
TOKENS = 2048
# the request later for a node that goes, and for one that is in again on a shard (its weights loaded), another there on
# its shard all along: measured as what each adds to a token's time, 20 x 16 of 640 nodes, two a shard, each up 1240 s
# and off 60 s on average (129 tokens of two runs, fitted with the shards left with one node)
GO_S, READY_S = 0.055, 0.084
SNAPSHOT_S = 1.5  # a snapshot of a shard's KV cache of 2048 steps got of another node, and as much for one more taken
WARM_S = 1800  # the nodes come and go for this long before the request drawn begins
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


def of_most(on, k):
    """what a token takes more, of the bound after_loss has for it, by the share f of the stages with a shard short of a
    node (on: how many nodes each shard has): a step waits at each such stage, and the stages with none go on as they
    were. Measured: 0.3 with 8 of 320 shards short (f about 0.33), 0.4 with 8 of 40 (0.36), 0.95 with 30 of 320
    (0.79)"""
    G, P, _ = facts.layout()
    f = sum(any(m < k for m in on[g * P : (g + 1) * P]) for g in range(G)) / G
    return min(0.95, max(0.0, 1.35 * f - 0.12))


@functools.cache
def more_s(k, there):
    """what a token takes more, `there` of the S k nodes there and every shard filled"""
    w, rng, got = recovery.World(k), random.Random(3), []
    for _ in range(20):
        r = recovery.draw(w, 1 - there / w.N, rng)
        if r["feasible"] and min(r["on"]):
            got.append(of_most(r["on"], k) * sum(after_loss.more_s(r["on"])))
    return st.mean(got) if got else 0.0


def among(k, X, A, B, token_s):
    """a token with nodes that come and go, but for the request's stops"""
    M, u = facts.layout()[2] * k - X, B / (A + B)
    return (token_s + more_s(k, round(M * (1 - u)))) / (1 - min(0.9, (GO_S + READY_S) * M / (A + B)))


def closed(k, X, A, B, token_s, n=TOKENS, snapshot=0):
    """Of S k nodes, X destroyed: u; the odds of enough nodes; shards emptied a second; a stop's length at the
    request's first step; the pace over n tokens, of one with nobody gone. snapshot: had whoever comes on a shard a
    snapshot of its KV cache every so many steps, it would replay half as many on average, however long the request"""
    G, P, S = facts.layout()
    N, M, u = S * k, S * k - X, B / (A + B)
    enough = binom_least(M, 1 - u, S)
    left = [math.comb(k, j) * math.comb(N - k, M - j) / math.comb(N, M) for j in range(k + 1)]
    # of a shard of j nodes, each there v of the time: how many of its last ones go, in A
    last = lambda j, v: j * v * (1 - v) ** (j - 1)  # noqa: E731
    emptied = S * (left[0] + sum(left[j] * last(j, 1 - u) for j in range(1, k + 1))) / A
    spare = max(0.0, M * (1 - u) - 1 - S)
    to_spare = [0.0, 0.0] + [left[j] * (j * (1 - u) - 1 + u**j) for j in range(2, k + 1)]
    again = sum(w * last(j - 1, 1 - u) / (1 + last(j - 1, 1 - u)) for j, w in enumerate(to_spare) if w)
    again /= sum(to_spare) or 1
    rate = emptied
    for _ in range(50):  # (those away from home, and who is there with them, are spared at no loss to a home)
        rate = emptied / (1 - again * (1 - min(1, 2 * rate * A / spare if spare else 1)))
    rate = max(rate, (S - spare) / A)
    t, t_r, R = among(k, X, A, B, token_s), replay.mean_step_s(), link.load_s()
    D0 = shard_lost.found_s() + R + (PULL_S if spare < S / 2 else 0) - t / 2
    slow, parts = 0.0, 64
    for i in range(parts):
        p = (i + 0.5) / parts * n
        again_s = (snapshot / 2 + SNAPSHOT_S / t_r if snapshot and p > snapshot else p) * t_r
        T = (R + again_s) / (1 - t_r / t)
        v = (1 - u) * math.exp(-T / A)
        replaying = S * sum(left[j] * max(0.0, last(j, v) - last(j, 1 - u)) for j in range(1, k + 1)) / A
        slow += math.exp(min(50, rate * (D0 + again_s) + replaying * T / 2)) / parts
    if snapshot:
        t += SNAPSHOT_S / snapshot
    return u, enough, rate, D0, enough * token_s / t / slow


# ---- drawn, one leaving after another


class World:
    """a layout and its times, seconds: `token` with no shard behind, R a shard's weights read, step one replayed,
    pull(m, j) a shard pulled of m nodes by j at once; F, T and C as in link"""

    def __init__(s, G, P, N, token, R, step, pull, F=4.0, T=1.0, C=0.25, c=facts.STORE):
        s.G, s.P, s.S, s.N, s.token, s.R, s.step, s.pull, s.F, s.T, s.C = G, P, G * P, N, token, R, step, pull, F, T, C
        cut = survival.block_starts(s.S, c)
        s.block = [b for b in range(len(cut) - 1) for _ in range(cut[b], cut[b + 1])]


def target(k, token=token_time.MEASURED_DEFAULT_S):
    """token: among the nodes that come and go (among)"""
    s, (G, P, S) = link.settings(), facts.layout()
    F, T = s["failure_timeout_ms"] / 1e3, s["poll_ms"] / 1e3
    return World(G, P, S * k, token, link.load_s(), replay.mean_step_s(), link.pull_s, F, T, link.meet_s())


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


def mixed(x, q):
    """the hash of a node and a shard by which who goes is settled (protocol/evidence/vacancies.cpp)"""
    m = (1 << 64) - 1
    h = ((x << 32 | q) + 0x9E3779B97F4A7C15) & m
    h = (h ^ h >> 30) * 0xBF58476D1CE4E5B9 & m
    h = (h ^ h >> 27) * 0x94D049BB133111EB & m
    return h ^ h >> 31


class Run:
    """one request of `tokens` steps, `made` of them made by `begin`, over the nodes there; .end (None: not by the
    horizon). A shard is behind while no node on it has replayed as far as the request is: the request goes as far as
    that shard's stage, and, past it, to the step's end: its token waits for the shard's rows of the head, which want
    its weights alone.
    snapshot: a node that comes replays from the last multiple of so many steps"""

    def __init__(s, w, nodes, leavings, tokens, rng, horizon, begin=0.0, made=0, snapshot=0):
        s.w, s.rng, s.tokens, s.horizon, s.snapshot = w, rng, tokens, horizon, snapshot
        s.up = set(nodes)
        s.on = [set() for _ in range(w.S)]
        # a node's shard; whether its KV cache is where the request is; when its weights are in; the step replayed from
        s.at, s.live, s.weights, s.of = {}, {}, {}, {}
        s.version = dict.fromkeys(nodes, 0)
        s.extra = {n: set() for n in nodes}  # shards pulled: in the storage from then on
        s.waits = {}  # a node on a shard no node there stores
        s.vacant = set()  # shards known to have no node
        s.pulling = []  # (block, until)
        s.q, s.seq, s.now, s.step, s.end = [], 0, 0.0, float(made), None
        s.begin_at = begin
        s.emptied = s.stops = s.pulls = 0
        s.stopped = s.longest = s.pull_s = 0.0
        s.since = None  # it stands still since
        s.behind = set()  # the shards that are
        for n in nodes:
            s.place(n, n % w.S, True)
        for x in range(w.S):  # what the destruction emptied, filled before the request
            if not s.on[x]:
                n = s.matched({x}).get(x)
                if n is None:
                    raise ValueError("no node to spare")
                s.leave(n)
                s.extra[n].add(x)
                s.place(n, x, True)
        s.behind.clear()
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
        if s.since is not None:
            s.goes_on()

    def push(s, t, f, *a):
        s.seq += 1
        heapq.heappush(s.q, (t, s.seq, f, a))

    def as_far_as(s):
        """how far the request goes with the shards there are behind, in steps"""
        whole = math.floor(s.step + 1e-9)
        to = s.tokens
        for x in s.behind:
            stage = whole + x // s.w.P / s.w.G
            if s.step > stage + 1e-9:
                stage = whole + 1 if any(s.weights[n] <= s.now for n in s.on[x]) else whole + 1 - 1e-6
            to = min(to, stage)
        return to

    def advance(s, t):
        if t <= s.begin_at:
            s.now = t
            return
        s.now = max(s.now, s.begin_at)
        while s.now < t:
            to = s.as_far_as()
            if to <= s.step + 1e-9:
                if s.since is None:
                    s.since = s.now
                    s.stops += 1
                s.now = t
                return
            if s.since is not None:
                s.goes_on()
            there = s.now + (to - s.step) * s.w.token
            if there > t:
                s.step += (t - s.now) / s.w.token
                s.now = t
                return
            s.step, s.now = to, there
            if to >= s.tokens:
                s.end = there
                return

    def goes_on(s):
        s.stopped += s.now - s.since
        s.longest = max(s.longest, s.now - s.since)
        s.since = None

    def look(s, x):
        if any(s.live[n] for n in s.on[x]):
            s.behind.discard(x)
        else:
            s.behind.add(x)

    def stores(s, n, x):
        return s.w.block[n % s.w.S] == s.w.block[x] or x in s.extra[n]

    def place(s, n, x, live=False):
        s.on[x].add(n)
        s.at[n] = x
        s.live[n] = live
        s.weights[n] = 0.0 if live else math.inf
        s.vacant.discard(x)

    def leave(s, n):
        s.version[n] += 1
        s.waits.pop(n, None)
        x = s.at.pop(n, None)
        if x is not None:
            s.on[x].discard(n)
            s.live[n] = False
            s.look(x)
        return x

    def spare(s):
        """the nodes that can be spared: of a shard with another there, of a lower id"""
        return [n for y in s.on if len(y) > 1 for n in sorted(y)[1:]]

    def matched(s, vacant):
        """by vacant shard, the node that goes: first those that store it, then those that leave a node on their shard
        that stores that one, then by the hash"""

        def order(n, x):
            leaves = any(s.stores(m, s.at[n]) for m in s.on[s.at[n]] if m != n)
            return (not s.stores(n, x), not leaves, mixed(n, x), n, x)

        goes, gone = {}, set()
        for *_, n, x in sorted(order(n, x) for n in s.spare() for x in vacant):
            if n not in gone and x not in goes:
                goes[x] = n
                gone.add(n)
        return goes

    def computes(s, n, at):
        """n's weights in at `at`: it replays from there, the request going on or not"""
        if s.snapshot and s.step >= s.snapshot:
            at += SNAPSHOT_S
        s.weights[n] = at
        s.push(max(at, s.now), s.replays, n, s.version[n])

    def replays(s, n, version):
        if version != s.version[n] or n not in s.up:
            return
        if s.weights[n] >= s.now - 1e-9:
            s.of[n] = s.step // s.snapshot * s.snapshot if s.snapshot else 0
        rest = math.floor(s.step + 1e-9) - s.of[n] - (s.now - s.weights[n]) / s.w.step
        if rest <= 1e-6:
            s.live[n] = True
            s.look(s.at[n])
        else:
            s.push(s.now + rest * s.w.step, s.replays, n, version)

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
        s.pulls += s.now >= s.begin_at
        s.pull_s += (done - s.now) * (s.now >= s.begin_at)
        s.push(done, s.pulled, n, s.version[n], x)
        s.computes(n, done + s.w.R)

    def pulled(s, n, version, x):
        if version == s.version[n]:
            s.extra[n].add(x)

    def off(s, n):
        if n not in s.up:
            return
        s.up.discard(n)
        x = s.leave(n)
        if x is not None and not s.on[x]:
            s.emptied += s.now >= s.begin_at
            s.push(s.now + s.w.F - link.last_word_s(), s.known, x)

    def known(s, x):
        """x is known by all to have no node, F after the last word of its last"""
        if not s.on[x]:
            s.vacant.add(x)
            s.push(s.now + s.rng.random() * s.w.C, s.fill)

    def fill(s):
        """a meeting period's: whoever is matched goes"""
        for x, n in s.matched(s.vacant).items():
            s.leave(n)
            s.begin(n, x)
            s.look(x)

    def back(s, n):
        s.up.add(n)
        s.place(n, n % s.w.S)
        s.computes(n, s.now + s.w.R)
        s.look(n % s.w.S)
        for y, z in list(s.waits.items()):
            if s.stores(n, z):
                s.leave(y)
                s.begin(y, z)
        if s.vacant:
            s.push(s.now + s.rng.random() * s.w.C, s.fill)


def drawn(k, X, A, B, token, seed, tokens=TOKENS, snapshot=0):
    """one draw: X of the nodes destroyed, the others coming and going WARM_S before the request; its pace against
    nobody gone, its longest stop, shards emptied an hour, whether done"""
    rng = random.Random(seed)
    w = target(k, among(k, X, A, B, token))
    horizon = WARM_S + GIVEN_UP * tokens * token
    while True:
        nodes = sorted(rng.sample(range(w.N), w.N - X))
        homes = {w.block[n % w.S] for n in nodes}
        if len(nodes) > w.S and len(homes) == len(set(w.block)):
            break
    r = Run(w, nodes, schedule(nodes, A, B, horizon, rng, steady=True), tokens, rng, horizon, WARM_S, snapshot=snapshot)
    took = (r.end if r.end is not None else horizon) - WARM_S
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
# ... those of which the pace with a snapshot is told
SNAPSHOTS = [(2, 0, 2, 1 / 12), (2, 0, 24, 1), (5, 800, 5, 1 / 2), (5, 800, 24, 1)]
SNAPSHOTS += [(5, 1200, 10, 1 / 2), (5, 1200, 24, 1), (5, 1200, 168, 1)]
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
    M, u = facts.layout()[2] * k - X, off / (up + off)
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
        key = f"drawn_{what}_{facts.layout()[2] * k - X}{'_left' if X else ''}_up{up:.3g}h_off{off * 60:.0f}m"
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
    for M in (S * 5 // 4, S * 2, S * 5 // 2, S * 3, S * 5):
        u = 0.0
        while u < 0.95 and binom_least(M, 1 - u - 0.001, S) >= 0.99:
            u += 0.001
        facts.say(f"off_most_99_{M}", f"{100 * u:.1f}%", f"of {M} left, off at once with {S} there 99% of the time")
    for X in (S * 5 // 2, S * 15 // 4):
        out = []
        for want in (0.5, 0.1, 0.01):
            lo, hi = 0.02, 200.0
            for _ in range(60):
                mid = math.sqrt(lo * hi)
                lo, hi = (mid, hi) if closed(5, X, mid * HOUR, 5 * MINUTE, t)[4] < want else (lo, mid)
            out.append(f"{hi:.2f}")
        facts.say(f"pace_half_tenth_hundredth_{S * 5 - X}_h", ",".join(out), "the mean time up, off 5 minutes")
    for k, X, up, off in SNAPSHOTS:
        for n in (512, TOKENS):
            now, cut = (closed(k, X, up * HOUR, off * HOUR, t, n, e)[4] for e in (0, 128))
            key = f"snapshot_128_{S * k - X}{'_left' if X else ''}_up{up}h_off{off * 60:.0f}m_n{n}"
            facts.say(key, f"{now:.2f},{cut:.2f}", f"the pace over {n} tokens; with a snapshot every 128 steps")
    # (replayed of the log, half the request on average, a shard emptied so often makes it a tenth slower)
    often = 0.1 / (replay.mean_step_s() * TOKENS / 2) * HOUR
    facts.say("snapshot_worth_a_tenth_emptied", f"{often:.1f}", f"shards emptied an hour, {TOKENS} tokens")
    tables()


if __name__ == "__main__":
    if sys.argv[1:]:  # draws: a longer look than the write-up's
        tables(int(sys.argv[1]))
    else:
        main()
