"""Churn drawn: one request over nodes that leave and come back, one leaving after another, by the rules of the recovery
alone (no datagram): who takes a shard with no node, what is pulled of how many, what is replayed. churn sets its closed
form beside it.
"""

import heapq
import math
import random

from . import facts, link, replay, snapshot, survival

HOUR = 3600
TOKENS = 2048
SNAPSHOT_S = link.value_s(snapshot.max_bytes(TOKENS))  # a snapshot got of another node, as much for one more taken
WARM_S = 1800  # the nodes come and go for this long before the request drawn begins
GIVEN_UP = 6  # a request not done in so many times what it takes with nobody gone is given up


class World:
    """a layout and its times, seconds: `token` with no shard behind, R a shard's weights read, step one replayed,
    pull(m, j) a shard pulled of m nodes by j at once; F, T and C as in link"""

    def __init__(s, G, P, N, token, R, step, pull, F=4.0, T=1.0, C=0.25, c=facts.SHARDS_PER_NODE):
        s.G, s.P, s.S, s.N, s.token, s.R, s.step, s.pull, s.F, s.T, s.C = G, P, G * P, N, token, R, step, pull, F, T, C
        cut = survival.block_starts(s.S, c)
        s.block = [b for b in range(len(cut) - 1) for _ in range(cut[b], cut[b + 1])]


def target(k, token):
    s, (G, P, S) = link.settings(), facts.layout()
    F, T = s["failure_timeout_ms"] / 1e3, s["refresh_interval_ms"] / 1e3
    return World(G, P, S * k, token, link.load_s(), replay.mean_step_s(), link.pull_s, F, T, link.gossip_interval_s())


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
    """the hash of a node and a shard by which who goes is settled (protocol/membership/vacant_shards.cpp)"""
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
        for x in range(w.S):  # what the destruction vacated, filled before the request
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
        """a gossip interval's: whoever is matched goes"""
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


def drawn(k, X, A, B, token, among, seed, tokens=TOKENS, snapshot=0):
    """one draw: X of the nodes destroyed, the others coming and going WARM_S before the request, a token `among` them
    but for the stops; its pace against `token`, with nobody gone, its longest stop, shards vacated an hour, whether
    done"""
    rng = random.Random(seed)
    w = target(k, among)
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
