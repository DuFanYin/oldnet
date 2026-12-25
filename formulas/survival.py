"""Survival: nodes drawn at random and killed at once, the odds the request is still answered bit for bit.

The request finishes if and only if at least S + 1 nodes are left and every shard is stored by a node left. The storage
is block_layout's: node n's home shard is n mod S, the S homes cut into blocks of at most C consecutive ones, as even as
can be, a node storing its home's whole block; so every shard stored is every block keeping a node. The odds of that,
and the most that may be killed for them, are survival-odds' (exact). Here, by the same counting (a polynomial of the
groups' ways to lose nodes): every group of nodes keeping j or more, for the blocks (the worst block's nodes left, which
sets the weights' pull: recovery) and for the shards (each still has a node of its own: with no copies of a
checkpoint off its shard, every checkpoint is still there).
"""

from math import comb

from . import facts

G, P, S = facts.layout()
N_LARGE, N_641 = S * 5 + 1, S * 2 + 1


def block_starts(S, c):
    """The blocks of homes: each block's first home, then S."""
    B = -(-S // c)
    return [b * S // B for b in range(B + 1)]


def home_counts(N, S):
    return [N // S + (h < N % S) for h in range(S)]


def block_sizes(N, S, c):
    """The nodes of each block: the nodes whose home is one of its homes."""
    homes, st = home_counts(N, S), block_starts(S, c)
    return [sum(homes[st[b] : st[b + 1]]) for b in range(len(st) - 1)]


def keeps_at_least(sizes, X, j):
    """The odds that, X of the sum(sizes) nodes killed at random, every group keeps j nodes or more: the ways to kill a
    of a group's s nodes leaving j (a < s - j + 1), multiplied over the groups, at z^X, over C(N, X)."""
    poly = [1]
    for s in sorted(sizes):
        ways = [comb(s, a) for a in range(max(s - j, -1) + 1)]
        new = [0] * min(len(poly) + len(ways) - 1, X + 1)
        for a, v in enumerate(poly):
            for b, u in enumerate(ways[: X + 1 - a]):
                new[a + b] += v * u
        poly = new
    return poly[X] / comb(sum(sizes), X) if len(poly) > X else 0.0


def worst_block(N, c, X, most=5):
    """Of the kill sets the request survives, the share whose worst block is left with 1, 2, ... most - 1, most or
    more."""
    sizes = block_sizes(N, S, c)
    at = [keeps_at_least(sizes, X, j) for j in range(1, most + 1)] + [0.0]
    return [(at[j] - at[j + 1]) / at[0] for j in range(most)]


def main():
    C = facts.STORE
    facts.head(f"{S} shards, each node storing {C}; nodes drawn at random and killed at once")
    X = N_LARGE * 3 // 4  # three quarters
    facts.say(
        "finish_1601_kill_1200", f"{facts.odds(N_LARGE, C, X) * 100:.2f}%", "the request finishes (survival-odds)"
    )
    for N in (N_LARGE, N_641):
        m = facts.most(N, C, 0.99)
        facts.say(f"most_killed_99_{N}", m, f"the most of {N} killed for 99% to finish (survival-odds)")
        facts.say(f"most_killed_99_{N}_share", f"{m / N * 100:.1f}%")
    kept = keeps_at_least(home_counts(N_LARGE, S), X, 1)
    # a node storing its own shard alone: every block one shard, so survival-odds of C = 1 counts the same
    assert f"{kept:.6e}" == f"{facts.odds(N_LARGE, 1, X):.6e}", "survival-odds says otherwise"
    facts.say(
        "checkpoints_kept_1601_kill_1200",
        f"{kept:.1e}",
        "every shard keeps a node of its own: with no copies off the shard, every checkpoint is still there",
    )
    w = worst_block(N_LARGE, C, X)
    for j in (1, 2, 3):
        facts.say(
            f"worst_block_left_{j}_1601_kill_1200",
            f"{w[j - 1] * 100:.0f}%",
            f"of those that finish, the worst block left with {j}",
        )


if __name__ == "__main__":
    main()
