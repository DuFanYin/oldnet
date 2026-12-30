"""Churn: nodes that keep leaving and coming back (each up for A on average, off for B, its storage kept): how fast a
request goes, and when it cannot.

Two conditions. The static one: enough nodes there at once (at least S of the M left, u = B / (A + B) of them off,
binomially). The dynamic one: a request goes when every shard has a node whose KV cache is where the request is. Its
stops come about as Poisson streams, each of rate L and of D on average, so it goes e^(-sum L D) of the time (an
infinite-server queue's chance of none in service). D grows with the request: whoever comes on a shard computes every
step again of its log.

  vacated, many spares   S (P(home left 0) + sum_j P(home left j) j (1 - u) u^(j - 1)) / A: a shard of j nodes loses
                         its last; one with none of its own left is kept by a node from elsewhere, vacated as that one
                         goes. Over 1 - r: who fills it leaves its own shard with one less until it goes itself and
                         comes back to its home, and r of the time that one is vacated before
  ... few spares         (S - spare) / A, spare = M (1 - u) - S - 1
  ... D(p)               found and filled (shard_lost.found_s), the weights read, and pulled where few store a block,
                         p steps replayed at t_r, less half a token
  its last one that computes gone, another there still replaying: as vacated, with the time a node replays for off,
                         less those vacated; T(p) / 2
  back                   T(p) = (R + p t_r) / (1 - t_r / t): a node back catches up with a request that goes on
  a token                more than with nobody gone: a value late as a node goes and as a node is in again (GO_S,
                         READY_S). Shards with unlike numbers of nodes are not in it: a node gives first to those
                         paired with it, so the nodes a token goes by are served as with nobody gone

Beside the closed form the same rules drawn one leaving after another (churn_drawn), for what it takes apart: the pulls,
nodes back before their shard is filled by another, too few nodes for a while.
"""

import math
import statistics as st
import sys
from collections.abc import Callable
from multiprocessing import Pool

from formulas.churn_drawn import Draw

from . import facts, link, replay, shard_lost, snapshot_cost, token_time
from .churn_drawn import HOUR, TOKENS, drawn, installed_s

MINUTE = 60
PULL_S = 8.0  # what the pulls add to a stop on average where nodes to spare are few: of the runs drawn
# s later that the request is for a node that goes, and for one that is in again on a shard, another being there all
# along: fitted to runs of 20 x 16 on 640 nodes, each up 1240 s and off 60 s on average
GO_S, READY_S = 0.055, 0.084


def binom_least(n: int, p: float, m: int) -> float:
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


type Cell = tuple[int, int, float, float]  # k, nodes destroyed, hours up, hours off
type Pace = tuple[float, float, float, float, float]
type Way = tuple[Callable[[float], float], Callable[[float, float], float]]  # pace_of's redone_s and back_s


def among(k: int, X: int, A: float, B: float, token_s: float) -> float:
    """a token with nodes that come and go, but for the request's stops"""
    M = facts.layout()[2] * k - X
    return token_s / (1 - min(0.9, (GO_S + READY_S) * M / (A + B)))


def pace_of(
    k: int,
    X: int,
    A: float,
    B: float,
    token_s: float,
    n: int,
    redone_s: Callable[[float], float],
    back_s: Callable[[float, float], float],
) -> Pace:
    """Of S k nodes, X destroyed: u; the odds of enough nodes; shards vacated a second; a stop's length at the
    request's first step; the pace over n tokens, of one with nobody gone. What is particular to a way of going on after
    a stop: redone_s(p), what is made again p steps on once a vacated shard's weights are in; back_s(p, t), how long
    until a node back computes with the request, a token of t seconds"""
    G, P, S = facts.layout()
    N, M, u = S * k, S * k - X, B / (A + B)
    enough = binom_least(M, 1 - u, S)
    left = [math.comb(k, j) * math.comb(N - k, M - j) / math.comb(N, M) for j in range(k + 1)]

    def last(j: int, v: float) -> float:
        """of a shard of j nodes, each there v of the time: how many of its last ones go, in A"""
        return j * v * (1 - v) ** (j - 1)

    emptied = S * (left[0] + sum(left[j] * last(j, 1 - u) for j in range(1, k + 1))) / A
    spare = max(0.0, M * (1 - u) - 1 - S)
    to_spare = [0.0, 0.0] + [left[j] * (j * (1 - u) - 1 + u**j) for j in range(2, k + 1)]
    again: float = sum(w * last(j - 1, 1 - u) / (1 + last(j - 1, 1 - u)) for j, w in enumerate(to_spare) if w)
    again /= sum(to_spare) or 1
    rate = emptied
    for _ in range(50):  # (those away from home, and who is there with them, are spared at no loss to a home)
        rate = emptied / (1 - again * (1 - min(1, 2 * rate * A / spare if spare else 1)))
    rate = max(rate, (S - spare) / A)
    t = among(k, X, A, B, token_s)
    D0 = shard_lost.found_s() + link.load_s() + (PULL_S if spare < S / 2 else 0) - t / 2
    slow, parts = 0.0, 64
    for i in range(parts):
        p = (i + 0.5) / parts * n
        T = back_s(p, t)
        v = (1 - u) * math.exp(-T / A)
        replaying = S * sum(left[j] * max(0.0, last(j, v) - last(j, 1 - u)) for j in range(1, k + 1)) / A
        slow += math.exp(min(50, rate * (D0 + redone_s(p)) + replaying * T / 2)) / parts
    return u, enough, rate, D0, enough * token_s / t / slow


def closed(
    k: int, X: int, A: float, B: float, token_s: float, n: int = TOKENS, snapshot: int = 0, copied: bool = True
) -> Pace:
    """pace_of the protocol, the log replayed a step at a time. snapshot: with a snapshot of the KV cache every so many
    steps. Whoever comes on a shard installs the latest that has come to its storage: it replays half as many steps on
    average, and those that the copies' way takes, however long the request. Who comes from another stage has the log
    up to there to fill first, which takes the longer the further the request is (snapshot_cost.installed_later_s). A
    token is slower by the upkeep (snapshot_cost). copied False: a node keeps the snapshots of its own shard alone,
    which costs no upkeep: a node back goes on from its own, who comes on a vacated shard has none"""
    t_r, R = replay.mean_step_s(), link.load_s()
    way = snapshot_cost.upkeep(facts.SHARDS_PER_NODE, snapshot, n)[1] if snapshot and copied else 0  # of an interval
    after = (0.5 + way) * snapshot  # the steps replayed from the snapshot on
    from_snapshot_s = installed_s() + after * t_r
    replayed_s = lambda p: from_snapshot_s if snapshot and p > snapshot else p * t_r
    back_s = lambda p, t: (R + replayed_s(p)) / (1 - t_r / t)
    other_stage = snapshot_cost.from_another_stage()
    filled_s = lambda p: other_stage * snapshot_cost.installed_later_s(p - after) if snapshot and p > after else 0
    redone_s = (lambda p: min(p * t_r, replayed_s(p) + filled_s(p))) if copied else lambda p: p * t_r
    u, enough, rate, D0, pace = pace_of(k, X, A, B, token_s, n, redone_s, back_s)
    if snapshot and copied:
        pace /= 1 + snapshot_cost.slower_over(facts.SHARDS_PER_NODE, snapshot, n)
    return u, enough, rate, D0, pace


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
SNAPSHOTS += [(5, 1200, 10, 1 / 2), (5, 1200, 24, 1), (5, 1200, 168, 1), (5, 0, 2, 1 / 12)]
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


def cell(a: tuple[str, Cell, float, int]) -> tuple[str, Cell, Draw | None]:
    """One draw of a cell of the tables, as a process of the pool takes it: (what, the cell, drawn()'s); None in place
    of the draw where too few nodes are there"""
    what, (k, X, up, off), token, seed = a
    M, u = facts.layout()[2] * k - X, off / (up + off)
    if binom_least(M, 1 - u, facts.layout()[2] + 1) < 0.5:
        return what, (k, X, up, off), None
    A, B = up * HOUR, off * HOUR
    return what, (k, X, up, off), drawn(k, X, A, B, token, among(k, X, A, B, token), seed)


def tables(draws: int = 16, jobs: int = 8) -> None:
    """Prints each cell of the write-up's tables: the medians of so many draws"""
    t, core = token_time.MEASURED_DEFAULT_S, token_time.MEASURED_CORE_S
    work = [("default", c, t) for c in WHOLE + HALF + MOST + VOLUNTEERS] + [("core", c, core) for c in CORE]
    got: dict[tuple[str, Cell], list[Draw | None]] = {}
    with Pool(jobs) as pool:
        for what, c, r in pool.imap_unordered(cell, [(w, c, t, 100 + i) for w, c, t in work for i in range(draws)]):
            got.setdefault((what, c), []).append(r)
    for what, c, token in work:
        (k, X, up, off), rs = c, [r for r in got[what, c] if r]
        key = f"drawn_{what}_{facts.layout()[2] * k - X}{'_left' if X else ''}_up{up:.3g}h_off{off * 60:.0f}m"
        if not rs:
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


def main() -> None:
    G, P, S = facts.layout()
    t = token_time.MEASURED_DEFAULT_S
    facts.print_heading(f"{S} shards, each node storing {facts.SHARDS_PER_NODE}; a token {t} s (measured)")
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
        own = closed(k, X, up * HOUR, off * HOUR, t, TOKENS, 128, copied=False)[4]
        key = f"snapshot_128_own_{S * k - X}{'_left' if X else ''}_up{up}h_off{off * 60:.0f}m"
        facts.say(key, f"{own:.2f}", f"... {TOKENS} tokens, the snapshots in a node's own storage alone")
    # (replayed of the log, half the request on average, a shard vacated so often makes it a tenth slower)
    often = 0.1 / (replay.mean_step_s() * TOKENS / 2) * HOUR
    facts.say("snapshot_worth_a_tenth_emptied", f"{often:.1f}", f"shards emptied an hour, {TOKENS} tokens")
    tables()


if __name__ == "__main__":
    if sys.argv[1:]:  # draws: a longer look than the write-up's
        tables(int(sys.argv[1]))
    else:
        main()
