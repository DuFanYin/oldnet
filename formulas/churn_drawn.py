"""Churn drawn: one request over nodes that leave and come back, one leaving after another, by the rules of the recovery
alone (no datagram): who takes a shard with no node, what is pulled of how many, what is replayed. churn sets its closed
form beside it.
"""

import heapq
import math
import random
from collections.abc import Callable, Iterable, Sequence

from . import facts, link, recovery, replay, snapshot, snapshot_cost

HOUR = 3600
TOKENS = 2048
WARM_S = 1800  # the nodes come and go for this long before the request drawn begins
GIVEN_UP = 6  # a request not done in so many times what it takes with nobody gone is given up


@facts.cached
def snapshot_s() -> float:
    """a KV cache got of another node"""
    return link.value_s(snapshot.max_bytes(TOKENS))


@facts.cached
def installed_s() -> float:
    """a snapshot in the own storage installed"""
    return snapshot_cost.install_s(snapshot.max_bytes(TOKENS))


def schedule(
    nodes: Iterable[int],
    A: float,
    B: float,
    horizon: float,
    rng: random.Random,
    start: float = 0.0,
    steady: bool = False,
) -> list[tuple[float, int, float]]:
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


def mixed(x: int, q: int) -> int:
    """the hash of a node and a shard by which who goes is settled (protocol/membership/vacant_shards.cpp)"""
    m = (1 << 64) - 1
    h = ((x << 32 | q) + 0x9E3779B97F4A7C15) & m
    h = (h ^ h >> 30) * 0xBF58476D1CE4E5B9 & m
    h = (h ^ h >> 27) * 0x94D049BB133111EB & m
    return h ^ h >> 31


class Run:
    """one request of `tokens` steps, `made` of them made by `begin`, over the nodes of a cluster (recovery.Cluster)
    that are there, a token `token` s with no shard behind; .end (None: not by the horizon). A shard is behind while no
    node on it has replayed as far as the request is: the request goes as far as that shard's stage, and, past it, to
    the step's end: its token waits for the shard's rows of the head, which want its weights alone.
    snapshot: a node that comes replays from the last multiple of so many steps, once its log of the stage is whole up
    to there. The log of a stage that it stores shards of by the layout goes as far as the request while the node is
    up; that of any other as far as the request was when the node left the stage"""

    def __init__(
        self,
        cluster: recovery.Cluster,
        token: float,
        nodes: Sequence[int],
        leavings: Iterable[tuple[float, int, float]],
        tokens: int,
        rng: random.Random,
        horizon: float,
        begin: float = 0.0,
        made: int = 0,
        snapshot: int = 0,
    ) -> None:
        self.cluster, self.token, self.replayed_step = cluster, token, replay.mean_step_s()
        self.rng, self.tokens, self.horizon, self.snapshot = rng, tokens, horizon, snapshot
        self.up = set(nodes)
        self.on: list[set[int]] = [set() for _ in range(cluster.S)]
        # by node
        self.at: dict[int, int] = {}  # its shard
        self.live: dict[int, bool] = {}  # its KV cache is where the request is
        self.weights: dict[int, float] = {}  # when its weights are in
        self.of: dict[int, float] = {}  # the step replayed from
        self.logged: dict[tuple[int, int], int] = {}  # by node and stage it has left: the steps of its log
        self.off_from: dict[int, int] = {}  # by node, when it was last off: the steps the request had made
        self.version = dict.fromkeys(nodes, 0)
        self.extra: dict[int, set[int]] = {n: set() for n in nodes}  # shards pulled: in the storage from then on
        self.waits: dict[int, int] = {}  # a node on a shard no node there stores
        self.vacant: set[int] = set()  # shards known to have no node
        self.pulling: list[tuple[int, float]] = []  # (block, until)
        self.q: list[tuple[float, int, Callable[..., None] | None, tuple[float, ...]]] = []
        self.seq, self.now, self.step = 0, 0.0, float(made)
        self.end: float | None = None
        self.begin_at = begin
        self.emptied = self.stops = self.pulls = 0
        self.stopped = self.longest = self.pull_s = 0.0
        self.since: float | None = None  # it stands still since
        self.behind: set[int] = set()  # the shards that are
        for n in nodes:
            self.place(n, n % cluster.S, True)
        for x in range(cluster.S):  # what the destruction vacated, filled before the request
            if not self.on[x]:
                goes = self.matched({x})
                if x not in goes:
                    raise ValueError("no node to spare")
                n = goes[x]
                self.leave(n)
                self.extra[n].add(x)
                self.place(n, x, True)
        self.behind.clear()
        self.logged.clear()  # (that was before the request)
        self.off_from.clear()
        for t, n, back in leavings:
            self.push(t, self.off, n)
            self.push(back, self.back, n)
        self.push(horizon, None)
        while self.q and self.end is None:
            t, _, f, a = heapq.heappop(self.q)
            self.advance(min(t, horizon))
            if self.end is None and f is None:
                break
            if self.end is None:
                f(*a)
        self.goes_on()

    def push(self, t: float, f: Callable[..., None] | None, *a: float) -> None:
        self.seq += 1
        heapq.heappush(self.q, (t, self.seq, f, a))

    def as_far_as(self) -> float:
        """how far the request goes with the shards there are behind, in steps"""
        whole = math.floor(self.step + 1e-9)
        to: float = self.tokens
        for x in self.behind:
            stage = whole + x // self.cluster.P / self.cluster.G
            if self.step > stage + 1e-9:
                stage = whole + 1 if any(self.weights[n] <= self.now for n in self.on[x]) else whole + 1 - 1e-6
            to = min(to, stage)
        return to

    def advance(self, t: float) -> None:
        if t <= self.begin_at:
            self.now = t
            return
        self.now = max(self.now, self.begin_at)
        while self.now < t:
            to = self.as_far_as()
            if to <= self.step + 1e-9:
                if self.since is None:
                    self.since = self.now
                    self.stops += 1
                self.now = t
                return
            self.goes_on()
            there = self.now + (to - self.step) * self.token
            if there > t:
                self.step += (t - self.now) / self.token
                self.now = t
                return
            self.step, self.now = to, there
            if to >= self.tokens:
                self.end = there
                return

    def goes_on(self) -> None:
        """it stands still no more, if it did"""
        if self.since is None:
            return
        self.stopped += self.now - self.since
        self.longest = max(self.longest, self.now - self.since)
        self.since = None

    def look(self, x: int) -> None:
        if any(self.live[n] for n in self.on[x]):
            self.behind.discard(x)
        else:
            self.behind.add(x)

    def stores(self, n: int, x: int) -> bool:
        return self.cluster.block[n % self.cluster.S] == self.cluster.block[x] or x in self.extra[n]

    def place(self, n: int, x: int, live: bool = False) -> None:
        self.on[x].add(n)
        self.at[n] = x
        self.live[n] = live
        self.weights[n] = 0.0 if live else math.inf
        self.vacant.discard(x)

    def leave(self, n: int) -> int | None:
        self.version[n] += 1
        self.waits.pop(n, None)
        x = self.at.pop(n, None)
        if x is not None:
            self.logged[n, x // self.cluster.P] = math.floor(self.step)
            self.on[x].discard(n)
            self.live[n] = False
            self.look(x)
        return x

    def spare(self) -> list[int]:
        """the nodes that can be spared: of a shard with another there, of a lower id"""
        return [n for y in self.on if len(y) > 1 for n in sorted(y)[1:]]

    def matched(self, vacant: set[int]) -> dict[int, int]:
        """by vacant shard, the node that goes: first those that store it, then those that leave a node on their shard
        that stores that one, then by the hash"""

        def order(n: int, x: int) -> tuple[bool, bool, int, int, int]:
            leaves = any(self.stores(m, self.at[n]) for m in self.on[self.at[n]] if m != n)
            return (not self.stores(n, x), not leaves, mixed(n, x), n, x)

        goes, gone = {}, set()
        for *_, n, x in sorted(order(n, x) for n in self.spare() for x in vacant):
            if n not in gone and x not in goes:
                goes[x] = n
                gone.add(n)
        return goes

    def computes(self, n: int, stored: float, logged: float = math.inf) -> None:
        """n has its shard's weights in its storage at `stored`, and so many steps of the stage's log: it loads them,
        and replays from there, the request going on or not"""
        at = stored + self.cluster.R
        if self.snapshot and self.step >= self.snapshot:
            installs = self.step // self.snapshot * self.snapshot
            at += snapshot_cost.installed_later_s(max(0, installs - logged)) + installed_s()
        self.weights[n] = at
        self.push(max(at, self.now), self.replays, n, self.version[n])

    def replays(self, n: int, version: int) -> None:
        if version != self.version[n] or n not in self.up:
            return
        if self.weights[n] >= self.now - 1e-9:
            self.of[n] = self.step // self.snapshot * self.snapshot if self.snapshot else 0
        rest = math.floor(self.step + 1e-9) - self.of[n] - (self.now - self.weights[n]) / self.replayed_step
        if rest <= 1e-6:
            self.live[n] = True
            self.look(self.at[n])
        else:
            self.push(self.now + rest * self.replayed_step, self.replays, n, version)

    def begin(self, n: int, x: int) -> None:
        self.place(n, x)
        is_kept = self.cluster.block[n % self.cluster.S] == self.cluster.block[x]
        logged = math.inf if is_kept else self.logged.get((n, x // self.cluster.P), 0)
        if self.stores(n, x):
            self.computes(n, self.now, logged)
            return
        m = sum(1 for y in self.up if self.stores(y, x))
        if not m:
            self.waits[n] = x
            return
        self.pulling = [p for p in self.pulling if p[1] > self.now]
        j = 1 + sum(p[0] == self.cluster.block[x] for p in self.pulling)
        done = self.now + link.pull_s(m, j)
        self.pulling.append((self.cluster.block[x], done))
        self.pulls += self.now >= self.begin_at
        self.pull_s += (done - self.now) * (self.now >= self.begin_at)
        self.push(done, self.pulled, n, self.version[n], x)
        self.computes(n, done, logged)

    def pulled(self, n: int, version: int, x: int) -> None:
        if version == self.version[n]:
            self.extra[n].add(x)

    def off(self, n: int) -> None:
        if n not in self.up:
            return
        self.up.discard(n)
        self.off_from[n] = math.floor(self.step)
        x = self.leave(n)
        if x is not None and not self.on[x]:
            self.emptied += self.now >= self.begin_at
            self.push(self.now + self.cluster.F - link.last_word_s(), self.known, x)

    def known(self, x: int) -> None:
        """x is known by all to have no node, F after the last word of its last"""
        if not self.on[x]:
            self.vacant.add(x)
            self.push(self.now + self.rng.random() * self.cluster.C, self.fill)

    def fill(self) -> None:
        """a gossip interval's: whoever is matched goes"""
        for x, n in self.matched(self.vacant).items():
            self.leave(n)
            self.begin(n, x)
            self.look(x)

    def back(self, n: int) -> None:
        self.up.add(n)
        self.place(n, n % self.cluster.S)
        self.computes(n, self.now, self.off_from.get(n, 0))
        self.look(n % self.cluster.S)
        for y, z in list(self.waits.items()):
            if self.stores(n, z):
                self.leave(y)
                self.begin(y, z)
        if self.vacant:
            self.push(self.now + self.rng.random() * self.cluster.C, self.fill)


# the pace, the longest stop, shards vacated an hour, whether done, s of pulls, shards vacated
type Draw = tuple[float, float, float, bool, float, int]


def drawn(
    k: int, X: int, A: float, B: float, token: float, among: float, seed: int, tokens: int = TOKENS, snapshot: int = 0
) -> Draw:
    """one draw: X of the nodes destroyed, the others coming and going WARM_S before the request, a token `among` them
    but for the stops; its pace against `token`, with nobody gone, its longest stop, shards vacated an hour, whether
    done"""
    rng = random.Random(seed)
    cluster = recovery.Cluster(k)
    horizon = WARM_S + GIVEN_UP * tokens * token
    while True:
        nodes = sorted(rng.sample(range(cluster.N), cluster.N - X))
        homes = {cluster.block[n % cluster.S] for n in nodes}
        if len(nodes) > cluster.S and len(homes) == len(set(cluster.block)):
            break
    r = Run(
        cluster,
        among,
        nodes,
        schedule(nodes, A, B, horizon, rng, steady=True),
        tokens,
        rng,
        horizon,
        WARM_S,
        snapshot=snapshot,
    )
    took = (r.end if r.end is not None else horizon) - WARM_S
    longest = max(r.longest, horizon - r.since if r.since is not None and r.end is None else 0)
    return r.step * token / took, longest, r.emptied / took * HOUR, r.end is not None, r.pull_s, r.emptied
