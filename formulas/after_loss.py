"""After a loss: what a token takes more once shards have unlike numbers of nodes.

Every node on a shard asks its counterpart for each value: the i-th of its shard asks the (i mod m)-th of the m that
make it. A node of a shard with few left so gives several the same, one after another on its link up, and the stage
waits for the last of them. The most loaded giver, stage by stage, more than with nobody gone:

  own all-reduces     2 (L - 15) l each: two rounds of slices, l a slice on the link up, L the most a node gives a
                      round
  to the next stage   h H + s l - (H + 16 l) of the node that gives h times what the stage hands on (H on the link up)
                      and s slices of its partial sum, then the next stage's round of the sum's slices, (L' - 15) l
  the head            (c - 19) I: the head's input, I on the link up, given c times where 19 with nobody gone
Every wait is taken as on the token's way, so the sum is a bound.
"""

import math
import random
import statistics as st

from . import facts, link, log, recovery, token_time

DRAWS = 60


def more_s(on):
    """on: how many nodes compute each shard"""
    G, P, S = facts.layout()
    p = facts.profile()
    up = link.up_bps() / 8
    wire = lambda b: b + math.ceil(b / link.fmt()["piece_bytes"]) * token_time.PIECE_HEAD  # noqa: E731
    slice_, H = wire(p["partial_bytes"] / P) / up, wire(p["handed_bytes"] + token_time.VALUE_HEAD) / up
    head = wire(p["head_in_bytes"] + token_time.VALUE_HEAD) / up
    # times[q][a][i]: how many of shard a's nodes have shard q's i-th for their counterpart
    times = lambda q, a: [sum(1 for x in range(on[a]) if x % on[q] == i) for i in range(on[q])]  # noqa: E731
    own = between = 0.0
    rounds = []  # the most slices a node of each stage gives a round of its own stage's
    for g in range(G):
        qs = range(g * P, (g + 1) * P)
        rounds.append(max(max(map(sum, zip(*(times(q, a) for a in qs if a != q), strict=True))) for q in qs))
        own += 2 * (rounds[g] - (P - 1)) * slice_ * sum(b > link.fmt()["piece_bytes"] for b in log.allreduces(g))
    for g in range(G - 1):
        qs = range(g * P, (g + 1) * P)
        most = 0.0
        for q in qs:
            h = times(q, q + P)
            s = [sum(v) for v in zip(*(times(q, a + P) for a in qs), strict=True)]
            most = max(most, *(a * H + b * slice_ for a, b in zip(h, s, strict=True)))
        between += most - (H + P * slice_) + (rounds[g + 1] - (P - 1)) * slice_
    last = (G - 1) * P
    c = max(max(map(sum, zip(*(times(last + r, g * P + r) for g in range(G - 1)), strict=True))) for r in range(P))
    return own, between, (c - (G - 1)) * head


def main():
    G, P, S = facts.layout()
    facts.head(f"{G} x {P}: a token's more, a bound: medians of {DRAWS} kill sets, tenth to nine tenths; seconds")
    for k, killed in ((2, 160), (3, 240), (3, 481), (3, 539), (5, 400), (5, 800), (5, 1130)):
        w, rng, got = recovery.World(k), random.Random(3), []
        while len(got) < DRAWS:
            r = recovery.draw(w, killed / w.N, rng)
            if r["feasible"] and min(r["on"]):
                got.append(more_s(r["on"]))
        v = sorted(sum(x) for x in got)
        facts.say(
            f"more_{w.N}_killed_{killed}_s",
            f"{st.median(v):.2f},{v[DRAWS // 10]:.2f}-{v[9 * DRAWS // 10]:.2f}",
            "own {:.2f}, between {:.2f}, the head {:.2f}".format(*(st.median(x[i] for x in got) for i in range(3))),
        )


if __name__ == "__main__":
    main()
