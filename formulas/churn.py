"""Churn: nodes that keep leaving and coming back (each up for A on average, off for B, its storage kept): how fast a
request goes, and when it cannot.

Two conditions. The static one: enough nodes there at once (at least S + 1 of the M left, u = B / (A + B) of them off,
binomially). The dynamic one: a request goes when no recovery is under way; the shards emptied come about as a Poisson
stream of rate L, each stopping the request for D on average, so it goes e^(-L D) of the time (an infinite-server
queue's chance of none in service).

  L, many spares   S sum_j P(home left j) j (1 - u) u^(j - 1) / A   (a shard of j nodes loses its last)
  L, few spares    (S - spare) / A, spare = M (1 - u) - S - 1
  D                found and assigned (F + F / 4 + T / 2), the coordinator's wait e^(M (F / 2) / (A + B)) - 1 polls (a
                   node gone is accounted for by none for F / 2: no assigning meanwhile), the weights read and pulled
                   where few store a block, the steps again from the completed checkpoint, half a token
  2048 tokens      t e^(L D0) (e^(L a n) - 1) / (L a n) per token where every stop starts all from nothing (a a step
                   again); D0 alone from a checkpoint
  back with a log  T = R + (p - c) t_r / (1 - t_r / t_token): a node back replays its log from its last snapshot c to p
"""

import math

from . import checkpoints, facts, link, token_time

HOUR, MINUTE = 3600, 60
PULL_S = 22.0  # what the pulls add to a stop on average where few store a block: measured of the event-by-event model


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


def closed(k, X, A, B, token_s):
    """Of S k + 1 nodes, X destroyed: u; the odds of enough nodes; shards emptied a second; a stop's length; the
    pace."""
    G, P, S = facts.layout()
    N, M, u = S * k + 1, S * k + 1 - X, B / (A + B)
    s = link.settings()
    F, T, E = s["failure_timeout_ms"] / 1e3, s["poll_ms"] / 1e3, s["checkpoint_every"]
    enough = binom_least(M, 1 - u, S + 1)
    left = [math.comb(k, j) * math.comb(N - k, M - j) / math.comb(N, M) for j in range(k + 1)]
    rate = S * (left[0] + sum(left[j] * j * (1 - u) * u ** (j - 1) for j in range(1, k + 1))) / A
    spare = M * (1 - u) - 1 - S
    rate = max(rate, (S - max(spare, 0)) / A)
    steps = E / 2 + checkpoints.COMPLETED_S / token_s + 0.5
    D = (
        F
        + F / 4
        + T / 2
        + T * (math.exp(min(50, F / 2 * M / (A + B))) - 1)
        + link.load_s()
        + (PULL_S if spare < S / 2 else 0)
        + checkpoints.FIRST_AGAIN_S
        + (steps - 1) * checkpoints.STEP_AGAIN_S
        - token_s / 2
    )
    return u, enough, rate, D, enough * math.exp(-rate * D)


def hours_2048(rate, D0, again, token_s, n=2048):
    x = rate * again * n
    return token_s * n * math.exp(rate * D0) * (math.expm1(x) / x if x > 1e-9 else 1) / HOUR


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
    spare = S * 5 // 4 - S  # 401 left: 80 to spare
    for A in (5, 10, 24, 72):
        r = (S - spare) / (A * HOUR)
        facts.say(
            f"hours_2048_401_up{A}h",
            f"{hours_2048(r, 41, 0, t):.1f},{hours_2048(r, 41, 0.14, t):.3g}",
            "from the checkpoint, all from nothing (41 s a stop)",
        )
    t_r = sorted(facts.profile()["stage_ms"])[len(facts.profile()["stage_ms"]) // 2] / 1e3
    for p in (100, 1000, 2048):
        facts.say(
            f"back_replay_{p}_s",
            f"{link.load_s() + p * t_r / (1 - t_r / t):.0f}",
            f"a node back replays {p} steps of its log, a step {t_r * 1e3:.0f} ms",
        )
    facts.say("back_replay_snapshots_128_s", f"{link.load_s() + 128 * t_r / (1 - t_r / t):.0f}", "a snapshot every 128")


if __name__ == "__main__":
    main()
