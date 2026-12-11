"""The odds that the requests can still be completed after k of the N nodes are killed at once, computed
exactly for the protocol's layout (docs/protocol.md); no run. Writes docs/figures/survival_odds.svg and
prints the tables.

  docker exec oldnet uv run --group plots -m analysis.survival_odds
  docker exec oldnet uv run --group plots -m analysis.survival_odds --table --shards 32
  docker exec oldnet uv run --group plots -m analysis.survival_odds --check
  docker exec oldnet uv run -m analysis.survival_odds --draw 512 5 128 1 [--want feasible]

The layout is protocol/layout.cpp's ring_layout: S shards (224: 14 stages of 16), N >= S nodes, node n's
home shard n mod S, its storage holding shards n mod S .. n mod S + c - 1 (mod S). k nodes are killed at
once, drawn at random without replacement (the simulation's killrand, the kill sets of --draw). The
requests can be completed if and only if
  1. N - k >= S: a node for every shard (a node is on one shard at a time), and
  2. every shard is stored by a node that is on (the shard read from its storage, or fetched from it).
Shard q is stored by the nodes whose home is q - c + 1 .. q, so 2 fails exactly when c consecutive
homes on the ring have lost all their nodes. Its odds are a dynamic program over the homes in order,
the state being how many homes in a row have lost all their nodes, each home's factor a polynomial in
the number of its nodes killed; the coefficient of x^k over C(N, k) is the answer. In floating point the
factors are taken at p = k / N (each node killed with probability p, so the coefficient is a
probability, not a count near 2^N), and the coefficient divided by the binomial probability of k.
The ring: the run of homes that lost all their nodes at the start is counted with the one at the end.
--check compares it with every kill set of small layouts and with random draws on the large ones, the
draws judged from the nodes' storage directly, not from the homes; --broken checks a program that
forgets the ring closes, which the check must fail.

The tables: for c shards a node stores and N nodes, the odds at 10-75 % killed, the largest fraction
killed whose odds are at least 90 % and 50 %, the bound 1 - S/N, and how many nodes a checkpoint is
sent to (the nodes off the shard that store it: those of the c - 1 homes before it; at most ~0.5 MB
each, runtime-240-nodes.md). --draw prints a kill set and what it leaves, as JSON: the nodes killed (a
SET: 0-3,7), whether it is feasible, the shards no node that is on stores, the homes that lost all
their nodes, the shards whose first node (the one on it at the start) was killed, and the fewest
shards that must be fetched (S minus a largest matching of shards to the nodes on that store them: a
node serves one shard). --want draws from SEED on until the set is feasible (or infeasible) and says
which seed it took.
"""
import argparse
import json
import math
import random
import subprocess
import sys

from experiments import ROOT

S_PHASE2 = 224                  # 14 stages of 16 (the design notes, 12-09)
STORES = (3, 5, 8)
NODES = (256, 448, 512, 768, 1024, 2048, 4096)
FRACTIONS = (0.10, 0.25, 0.50, 0.75)
CHECKPOINT_MB = 0.5             # the most a checkpoint of a shard was (runtime-240-nodes.md)
LINK_MBIT = 100


def home_counts(N, S):
    """the nodes of each home shard (node n's home is n mod S)"""
    return [N // S + (1 if h < N % S else 0) for h in range(S)]


def p_stored(N, c, k, S=S_PHASE2, wrap=True):
    """P(every shard still stored | k of the N nodes killed, drawn at random): exact (the ring's dynamic
    program, module docstring). wrap=False forgets that the ring closes: only --broken's."""
    import numpy as np
    c = min(c, S)
    if k <= 0:
        return 1.0
    if k >= N:
        return 0.0
    r = home_counts(N, S)
    p = k / N
    L = k + 1                   # only the coefficients up to x^k matter

    def shift(f, n, w):
        g = np.zeros(L)
        if n < L:
            g[n:] = f[:L - n] * w
        return g

    def alive(n):               # P(j of the home's n nodes killed), j < n: the home still has a node
        return np.array([math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n)])

    total = 0.0
    for a in range(c):          # the run at the start: homes 0 .. a-1 lost all their nodes, home a did not
        f = np.zeros(L)
        f[0] = 1.0
        for h in range(a):
            f = shift(f, r[h], p ** r[h])
        f = np.convolve(f, alive(r[a]))[:L]
        state = [f] + [np.zeros(L) for _ in range(c - 1)]   # by the run of homes at the end that lost all
        for h in range(a + 1, S):
            n, dead = r[h], p ** r[h]
            new = [np.convolve(sum(state), alive(n))[:L]]
            new += [shift(state[t], n, dead) for t in range(c - 1)]
            state = new
        total += sum(state[t][k] for t in range(c) if a + t < c or not wrap)
    log_pmf = (math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1)
               + k * math.log(p) + (N - k) * math.log1p(-p))
    return min(1.0, max(0.0, total / math.exp(log_pmf)))


def p_feasible(N, c, k, S=S_PHASE2):
    return p_stored(N, c, k, S) if N - k >= S else 0.0


def survivable(N, c, odds, S=S_PHASE2):
    """the most nodes that can be killed at once with the odds of completing at least `odds` (the odds
    only fall as k grows: a kill set's subsets leave at least as much)"""
    lo, hi = 0, N - S           # p_feasible(lo) >= odds; above N - S it is 0
    if p_feasible(N, c, hi, S) >= odds:
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if p_feasible(N, c, mid, S) >= odds:
            lo = mid
        else:
            hi = mid
    return lo


def receivers(N, c, S=S_PHASE2):
    """the fewest and most nodes a shard's checkpoint is sent to at the start: those off the shard that
    store it, the nodes of the c - 1 homes before it"""
    r = home_counts(N, S)
    each = [sum(r[(q - j) % S] for j in range(1, min(c, S))) for q in range(S)]
    return min(each), max(each)


# ---------------------------------------------------------------- one kill set

def stores_of(n, c, S):
    return {(n % S + j) % S for j in range(min(c, S))}


def unstored_of(N, c, on, S):
    """the shards no node of `on` stores, from the nodes' storage directly (not from the homes)"""
    stored = set()
    for n in on:
        stored |= stores_of(n, c, S)
    return sorted(set(range(S)) - stored)


def judge(N, c, killed, S=S_PHASE2):
    """what a kill set leaves"""
    dead = set(killed)
    on = [n for n in range(N) if n not in dead]
    unstored = unstored_of(N, c, on, S)
    r = home_counts(N, S)
    lost = [h for h in range(S) if all(h + i * S in dead for i in range(r[h]))]
    feasible = len(on) >= S and not unstored
    fetches = S - matching(on, c, S) if feasible else None
    return {"alive": len(on), "feasible": feasible, "unstored": unstored, "homes_lost": len(lost),
            "first_nodes_lost": sum(1 for q in range(min(S, N)) if q in dead), "fetches_at_least": fetches}


def matching(on, c, S):
    """a largest matching of shards to the nodes that are on and store them (Kuhn's augmenting paths)"""
    by_shard = {q: [] for q in range(S)}
    for n in on:
        for q in stores_of(n, c, S):
            by_shard[q].append(n)
    owner = {}

    def augment(q, seen):
        for n in by_shard[q]:
            if n in seen:
                continue
            seen.add(n)
            if n not in owner or augment(owner[n], seen):
                owner[n] = q
                return True
        return False

    sys.setrecursionlimit(max(10000, 4 * S))
    return sum(augment(q, set()) for q in range(S))


def as_set(nodes):
    """0-3,7: ranges of consecutive nodes"""
    out, nodes = [], sorted(nodes)
    i = 0
    while i < len(nodes):
        j = i
        while j + 1 < len(nodes) and nodes[j + 1] == nodes[j] + 1:
            j += 1
        out.append(f"{nodes[i]}" if i == j else f"{nodes[i]}-{nodes[j]}")
        i = j + 1
    return ",".join(out)


def draw(N, c, k, seed, S=S_PHASE2, want=None):
    for s in range(seed, seed + 100000):
        killed = sorted(random.Random(s).sample(range(N), k))
        res = judge(N, c, killed, S)
        if want is None or res["feasible"] == (want == "feasible"):
            return {"N": N, "c": c, "k": k, "S": S, "seed": s, "killed": as_set(killed), **res}
    sys.exit(f"survival_odds: no {want} kill set of {k} in 100000 seeds from {seed}")


# ---------------------------------------------------------------- checks

def check(wrap=True):
    """the dynamic program against every kill set of small layouts, then against random draws judged
    from the storage (judge()'s way) on the large ones; False if any differs"""
    import itertools

    import numpy as np
    ok, worst = True, 0.0
    for S, Ns in ((4, (4, 6, 9, 12)), (5, (5, 7, 11, 15)), (7, (7, 9, 15))):
        for N in Ns:
            for c in (1, 2, 3):
                for k in range(N + 1):
                    sets = list(itertools.combinations(range(N), N - k))     # the nodes left on
                    stored = sum(not unstored_of(N, c, on, S) for on in sets) / len(sets)
                    got = p_stored(N, c, k, S, wrap)
                    worst = max(worst, abs(got - stored))
                    if abs(got - stored) > 1e-9:
                        ok = False
    print(f"check, every kill set of S = 4, 5 (N up to 3S) and 7 (up to 2S + 1), c 1-3, every k: "
          f"largest difference {worst:.1e}")
    rng = np.random.default_rng(1)
    T = 20000
    for N, c, f in ((256, 3, 0.25), (512, 3, 0.25), (512, 5, 0.5), (768, 5, 0.6), (1024, 5, 0.7), (1024, 8, 0.75)):
        k, S = round(f * N), S_PHASE2
        st = np.zeros((N, S), dtype=np.float32)
        for n in range(N):
            st[n, sorted(stores_of(n, c, S))] = 1
        on = np.ones((T, N), dtype=np.float32)
        for t in range(T):
            on[t, rng.choice(N, k, replace=False)] = 0
        drawn = float(((on @ st) > 0).all(axis=1).mean())
        got = p_stored(N, c, k, S, wrap)
        sigma = math.sqrt(max(got * (1 - got), 1e-4) / T)
        good = abs(drawn - got) <= 4 * sigma
        ok &= good
        print(f"check, {T} random kill sets of {k} of {N}, c = {c}: computed {got:.4f}, drawn {drawn:.4f} "
              f"({(drawn - got) / sigma:+.1f} sigma){'' if good else '  DIFFERS'}")
    return ok


# ---------------------------------------------------------------- tables and the figure

def table(S):
    print(f"Odds that the requests can be completed when k = round(f N) of N nodes are killed at once, drawn at "
          f"random; S = {S} shards, each node storing c\n")
    head = " ".join(f"{f:>6.0%}" for f in FRACTIONS)
    print(f" c     N  {head}   at 90%  at 50%  1 - S/N   a checkpoint sent to (MB, s on one link)")
    for c in STORES:
        for N in NODES:
            if N < S:
                continue
            ps = [p_feasible(N, c, round(f * N), S) for f in FRACTIONS]
            s90, s50 = survivable(N, c, 0.9, S) / N, survivable(N, c, 0.5, S) / N
            lo, hi = receivers(N, c, S)
            mb = hi * CHECKPOINT_MB
            cells = " ".join(f"{p:>6.3f}" for p in ps)
            print(f"{c:>2} {N:>5}  {cells}   {s90:>6.1%}  {s50:>6.1%}  {1 - S / N:>6.1%}   "
                  f"{lo}-{hi} nodes ({mb:.1f} MB, {mb * 8 / LINK_MBIT:.2f} s)")
        print()


def figure(S):
    import matplotlib.pyplot as plt

    from analysis import figures as fg
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for color, N in zip(fg.S, (256, 512, 1024, 2048), strict=True):
        ks = sorted({round(N * i / 100) for i in range(0, 100)})
        ax.plot([100 * k / N for k in ks], [p_feasible(N, 5, k, S) for k in ks], color=color)
        ax.annotate(f"{N}", (100 * (1 - S / N), 0), xytext=(2, 6), textcoords="offset points", fontsize=9,
                    color=color)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("% of the nodes killed at once")
    ax.set_ylabel("odds the requests can be completed")
    ax.set_title("Each node storing 5 shards: 256, 512, 1024, 2048 nodes")
    ax = axes[1]
    Ns = [256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048, 2560, 3072, 4096]
    ax.plot(Ns, [100 * (1 - S / N) for N in Ns], color=fg.INK2, lw=1.2, ls="--")
    items = [(Ns[-1], 100 * (1 - S / Ns[-1]), "every node left is needed")]
    for color, c in zip(fg.S, STORES, strict=False):
        ys = [100 * survivable(N, c, 0.9, S) / N for N in Ns]
        ax.plot(Ns, ys, color=color, **fg.MARK)
        items.append((Ns[-1], ys[-1], f"{c} shards a node"))
    ax.set_xscale("log", base=2)
    ax.set_xticks([256, 512, 1024, 2048, 4096])
    ax.set_xticklabels(["256", "512", "1024", "2048", "4096"])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel("nodes")
    ax.set_ylabel("% that can be killed, 90% odds")
    ax.set_title("More nodes: a larger fraction can be killed")
    fg.end_labels(ax, items)
    describe = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    fg.footer(fig, f"computed, analysis/survival_odds.py (S = {S} shards, ring storage; {describe})")
    fig.tight_layout()
    fg.save(fig, "survival_odds")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards", type=int, default=S_PHASE2, help="S")
    ap.add_argument("--table", action="store_true", help="the tables only, no figure")
    ap.add_argument("--check", action="store_true", help="the exact odds against every set and random draws")
    ap.add_argument("--broken", action="store_true", help="--check of a program that forgets the ring closes: "
                    "it must fail")
    ap.add_argument("--draw", nargs=4, type=int, metavar=("N", "C", "K", "SEED"), help="a kill set, as JSON")
    ap.add_argument("--want", choices=("feasible", "infeasible"))
    a = ap.parse_args(argv)
    if a.draw:
        N, c, k, seed = a.draw
        if not (a.shards <= N and 0 <= k <= N and c >= 1):
            sys.exit("survival_odds: --draw N C K SEED with S <= N, 0 <= K <= N, C >= 1")
        print(json.dumps(draw(N, c, k, seed, a.shards, a.want)))
        return
    if a.check or a.broken:
        ok = check(wrap=not a.broken)
        print("check: " + ("PASS" if ok else "FAIL"))
        sys.exit(0 if ok else 1)
    table(a.shards)
    if not a.table:
        figure(a.shards)


if __name__ == "__main__":
    main()
