"""After a loss: what a token takes more once shards have unlike numbers of nodes.

Every node on a shard asks its counterpart for each value: the i-th of its shard asks the (i mod m)-th of the m that
make it. A node of a shard with few left so provides several the same, one after another on its uplink, and the stage
waits for the last of them. The most loaded provider, stage by stage, more than with nobody gone:

  own all-reduces     2 (L - 15) l each: two rounds of slices, l a slice on the uplink, L the most a node provides a
                      round
  to the next stage   h H + s l - (H + 16 l) of the node that provides h times the stage output (H on the uplink)
                      and s slices of its partial sum, then the next stage's round of the sum's slices, (L' - 15) l
  the head            (c - 19) I: the head's input, I on the uplink, provided c times where 19 with nobody gone
Every wait is taken as on the token's way, so the sum is a bound. With few shards short of a node a token takes less of
it: a step waits at each stage with such a shard, and the stages with none go on as they were (share).
"""

import random
import statistics as st

from . import facts, log, recovery, token_time

DRAWS = 60


def share(on, k):
    """What a token takes more, of the bound (more_s), by the share f of the stages with a shard short of a node; on:
    how many nodes each shard has. The line is fitted to three measured: 0.3 of the bound with 8 of 320 shards short
    (f about 0.33), 0.4 with 8 of 40 (0.36), 0.95 with 30 of 320 (0.79)"""
    G, P, _ = facts.layout()
    f = sum(any(m < k for m in on[g * P : (g + 1) * P]) for g in range(G)) / G
    return min(0.95, max(0.0, 1.35 * f - 0.12))


def more_s(on):
    """What a token takes more at most, s: at the stages' own all-reduces, between the stages, at the head. on: how many
    nodes compute each shard"""
    G, P, S = facts.layout()
    inputs = token_time.target()
    link_s = lambda b: inputs.uplink_ms(inputs.wire(b)) / 1e3  # a value on an uplink
    slice_, H, head = link_s(inputs.partial_sum / P), link_s(inputs.stage_output), link_s(inputs.headin)
    # times[q][a][i]: how many of shard a's nodes have shard q's i-th for their counterpart
    times = lambda q, a: [sum(1 for x in range(on[a]) if x % on[q] == i) for i in range(on[q])]
    own = between = 0.0
    rounds = []  # the most slices a node of each stage gives a round of its own stage's
    for g in range(G):
        qs = range(g * P, (g + 1) * P)
        rounds.append(max(max(map(sum, zip(*(times(q, a) for a in qs if a != q), strict=True))) for q in qs))
        own += 2 * (rounds[g] - (P - 1)) * slice_ * sum(b > inputs.piece for b in log.allreduces(g))
    for g in range(G - 1):
        qs = range(g * P, (g + 1) * P)
        max_s = 0.0
        for q in qs:
            h = times(q, q + P)
            s = [sum(v) for v in zip(*(times(q, a + P) for a in qs), strict=True)]
            max_s = max(max_s, *(a * H + b * slice_ for a, b in zip(h, s, strict=True)))
        between += max_s - (H + P * slice_) + (rounds[g + 1] - (P - 1)) * slice_
    last = (G - 1) * P
    c = max(max(map(sum, zip(*(times(last + r, g * P + r) for g in range(G - 1)), strict=True))) for r in range(P))
    return own, between, (c - (G - 1)) * head


def print_more_and_expected(name, got, k):
    """got: the shards' nodes, a draw each"""
    more = [more_s(on) for on in got]
    v = sorted(sum(x) for x in more)
    facts.say(
        f"more_{name}_s",
        f"{st.median(v):.2f},{v[len(v) // 10]:.2f}-{v[9 * len(v) // 10]:.2f}",
        "own {:.2f}, between {:.2f}, the head {:.2f}".format(*(st.median(x[i] for x in more) for i in range(3))),
    )
    shares = [share(on, k) * sum(x) for on, x in zip(got, more, strict=True)]
    facts.say(f"expected_{name}_s", f"{st.median(shares):.2f}", "... by the share of the stages with a shard short")


def main():
    G, P, S = facts.layout()
    facts.print_heading(
        f"{G} x {P}: a token's more, a bound: medians of {DRAWS} kill sets, tenth to nine tenths; seconds"
    )
    for k, killed in ((2, 160), (3, 240), (3, 481), (3, 539), (5, 400), (5, 800), (5, 1130)):
        cluster, rng, got = recovery.Cluster(k), random.Random(3), []
        while len(got) < DRAWS:
            r = recovery.draw(cluster, killed / cluster.N, rng)
            if r["feasible"] and min(r["on"]):
                got.append(r["on"])
        print_more_and_expected(f"{cluster.N}_killed_{killed}", got, k)
    rng = random.Random(3)
    short = [set(rng.sample(range(S), 8)) for _ in range(DRAWS)]
    print_more_and_expected("8_shards_of_2_short", [[2 - (q in xs) for q in range(S)] for xs in short], 2)


if __name__ == "__main__":
    main()
