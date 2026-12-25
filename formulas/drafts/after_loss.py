"""Draft. After a share f of the nodes is gone, what a token waits more: the asks for a value many hold are paired by
the layout; an asker whose counterpart is gone lands on a giver that is there (drawn at random: an approximation),
and a giver sends each H asked of it, one after another, before the partial sum its stage waits for. The stage waits
for its most loaded giver; the head, the last stage's H to every other node.

  wait = sum over the stages but the last of (c_g - 1) l_H + (c_head - (G - 1))+ l_H
"""

import random
import statistics as st

from .. import facts, link

H_WIRE = 33.7e3  # an H on the wire, bytes: measured


def boundary(P, k, f, rng):
    giv = [(s, r) for s in range(P) for r in range(k) if rng.random() > f]
    ask = [(s, r) for s in range(P) for r in range(k) if rng.random() > f]
    if not giv or not ask:
        return None
    load = dict.fromkeys(giv, 0)
    for a in ask:
        load[a if a in load else rng.choice(giv)] += 1
    return max(load.values()) - 1


def head(G, P, k, f, rng):
    n = P * k
    last = [i for i in range(n) if rng.random() > f]
    others = sum(1 for _ in range((G - 1) * n) if rng.random() > f)
    if not last:
        return None
    load = dict.fromkeys(last, 0)
    for _ in range(others):
        j = rng.randrange(n)
        load[j if j in load else rng.choice(last)] += 1
    return max(0, max(load.values()) - (G - 1))


def waits(G, P, k, f, rng, draws=300):
    lH = H_WIRE * 8 / link.up_bps()
    out = []
    for _ in range(draws):
        rs = [boundary(P, k, f, rng) for _ in range(G - 1)]
        h = head(G, P, k, f, rng)
        if None in rs or h is None:
            continue
        out.append((sum(rs) + h) * lH)
    return out


def main():
    rng = random.Random(1)
    facts.head("half the nodes and a bit gone (0.48), two a shard; medians of 300 draws, seconds")
    for G, P in ((4, 4), (4, 16), facts.layout()[:2]):
        v = sorted(waits(G, P, 2, 0.48, rng))
        facts.say(
            f"wait_{G}x{P}_s",
            f"{st.median(v):.3f}",
            f"tenth to nine tenths {v[len(v) // 10]:.3f}-{v[9 * len(v) // 10]:.3f}",
        )


if __name__ == "__main__":
    main()
