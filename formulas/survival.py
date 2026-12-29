"""Survival: nodes drawn at random and killed at once, the odds the request is still answered bit for bit.

The request finishes if and only if at least S nodes are left and every shard is stored by a node left. The storage is
make_block_layout's: node n's home shard is n mod S, the S homes cut into blocks of at most C consecutive ones, as even
as can be, a node storing its home's whole block; so every shard stored is every block keeping a node. The odds of that,
and the most that may be killed for them, are survival-odds' (exact). Here, by the same counting (a polynomial of the
groups' ways to lose nodes): every group of nodes keeping j or more, for the blocks (the worst block's nodes left, which
sets the weights' pull: recovery) and for the shards (each still has a node of its own: none has to move).

Two bounds make it up, and the first to be met decides: enough nodes, and every block's weights on one of them. A node
on one shard at a time, S nodes; were each to serve m in turn, S / m (its weights read of the storage every token:
rotation). The second bound knows no m: whoever takes over, a shard that no node stores is lost.

Beside it, by the same counting, what other ways to keep a group going leave of the same nodes: each shard's nodes a
majority of themselves; five nodes that decide for all; no node moving to another shard; and a stage's logs, on all its
nodes or on one node a shard.
"""

from collections.abc import Callable
from fractions import Fraction
from math import ceil, comb

from . import facts


def block_starts(S: int, c: int) -> list[int]:
    """The blocks of homes: each block's first home, then S."""
    B = -(-S // c)
    return [b * S // B for b in range(B + 1)]


def home_counts(N: int, S: int) -> list[int]:
    return [N // S + (h < N % S) for h in range(S)]


def block_sizes(N: int, S: int, c: int) -> list[int]:
    """The nodes of each block: the nodes whose home is one of its homes."""
    homes, st = home_counts(N, S), block_starts(S, c)
    return [sum(homes[st[b] : st[b + 1]]) for b in range(len(st) - 1)]


def keeps_at_least(sizes: list[int], X: int, j: int) -> Fraction:
    """The odds that, X of the sum(sizes) nodes killed at random, every group keeps j nodes or more: the ways to kill a
    of a group's s nodes leaving j (a < s - j + 1), multiplied over the groups, at z^X, over C(N, X) (exact)."""
    poly = [1]
    for s in sorted(sizes):
        ways = [comb(s, a) for a in range(max(s - j, -1) + 1)]
        new = [0] * min(len(poly) + len(ways) - 1, X + 1)
        for a, v in enumerate(poly):
            for b, u in enumerate(ways[: X + 1 - a]):
                new[a + b] += v * u
        poly = new
    return Fraction(poly[X], comb(sum(sizes), X)) if len(poly) > X else Fraction(0)


def worst_block(N: int, c: int, X: int, max_left: int = 5) -> list[float]:
    """Of the kill sets the request survives, the share whose worst block is left with 1, 2, ... max_left - 1 nodes, and
    with max_left or more."""
    sizes = block_sizes(N, facts.layout()[2], c)
    at = [keeps_at_least(sizes, X, j) for j in range(1, max_left + 1)] + [0]
    return [float((at[j] - at[j + 1]) / at[0]) for j in range(max_left)]


def all_killed(N: int, X: int, n: int) -> Fraction:
    """The odds that n nodes given are all among the X of N killed."""
    return Fraction(comb(N - n, X - n), comb(N, X))


def most_of(N: int, X: int, n: int) -> Fraction:
    """The odds that more than half of n nodes given are left."""
    return Fraction(sum(comb(n, a) * comb(N - n, X - a) for a in range((n + 1) // 2)), comb(N, X))


def max_killed(odds_of: Callable[[int], Fraction], N: int, want: Fraction) -> int:
    """The most of N nodes killed with which odds_of(X), which falls as X grows, is at least `want`."""
    lo, hi = 0, N
    while lo < hi:
        X = (lo + hi + 1) // 2
        lo, hi = (X, hi) if odds_of(X) >= want else (lo, X - 1)
    return lo


def weights_most_killed(N: int, S: int, c: int, want: Fraction = Fraction(99, 100)) -> int:
    """The most killed with which every one of S shards is stored by a node left, with the odds wanted."""
    sizes = block_sizes(N, S, c)
    return max_killed(lambda X: keeps_at_least(sizes, X, 1), N, want)


def most_killed(N: int, S: int, c: int, in_turn: int = 1) -> int:
    """The most killed for 99% to finish, a node serving so many shards in turn: the lesser of the two bounds."""
    return min(N - ceil(S / in_turn), weights_most_killed(N, S, c))


def none_pulled(N: int, S: int, c: int, X: int) -> float:
    """Of the kill sets the request survives, the share with no weights pulled: as many nodes left in every block as it
    has shards."""
    sizes, starts = block_sizes(N, S, c), block_starts(S, c)
    longest = max(b - a for a, b in zip(starts, starts[1:], strict=False))
    return float(keeps_at_least(sizes, X, longest) / keeps_at_least(sizes, X, 1))


def bounds(N: int) -> None:
    """the two bounds, by the shards a node stores and those it serves in turn"""
    S, other = facts.layout()[2], facts.layout(facts.OTHER_DATA)[2]
    share = lambda X: f"{X / N * 100:.1f}%"
    for c in (8, 16, 32):
        by_turns = [most_killed(N, S, c, m) for m in (1, 2, 4)]
        assert by_turns[0] == facts.max_killed(N, c, 0.99), "survival-odds says otherwise"
        facts.say(f"bound_c{c}", ",".join(map(share, by_turns)), "killed for 99%: 1, 2, 4 shards served in turn")
        facts.say(f"bound_c{c}_weights", share(weights_most_killed(N, S, c)), "... the weights' bound alone")
    left = float(keeps_at_least(block_sizes(N, S, facts.SHARDS_PER_NODE), N - S, 1))
    facts.say(f"finish_{N}_left_{S}", f"{left * 100:.2f}%", "as few nodes left as shards")
    three = float(keeps_at_least(block_sizes(N, S, facts.SHARDS_PER_NODE), N * 3 // 4, 1))
    facts.say(f"finish_{N}_kill_{N * 3 // 4}_finer", f"{three * 100:.3f}%", "three quarters killed")
    X = most_killed(N, other, facts.SHARDS_PER_NODE)
    facts.say(f"most_killed_99_{N}_of_{other}_shards", X, "the other layout's shards")
    facts.say(f"most_killed_99_{N}_of_{other}_shards_share", share(X))
    for shards in (S, other):
        none = none_pulled(N, shards, facts.SHARDS_PER_NODE, N * 3 // 4)
        facts.say(f"none_pulled_{shards}_shards", f"{none * 100:.0f}%", "three quarters killed: no weights pulled")


def compared(k: int) -> None:
    """k nodes a shard: what other ways leave"""
    G, P, S = facts.layout()
    N = S * k
    majorities = lambda X: keeps_at_least(home_counts(N, S), X, k // 2 + 1)
    five = lambda X: most_of(N, X, 5)
    blocks = block_sizes(N, S, facts.SHARDS_PER_NODE)
    half, three = N // 2, N * 3 // 4
    facts.say("fails_1600_kill_800", f"{float(1 - keeps_at_least(blocks, half, 1)):.1e}", "half killed: not finished")
    facts.say("fails_1600_kill_1200", f"{float(1 - keeps_at_least(blocks, three, 1)):.1e}", "three quarters killed")
    facts.say("fails_1600_left_320", f"{float(1 - keeps_at_least(blocks, N - S, 1)):.1e}", "as few left as shards")
    for name, odds, what in (
        ("shard_majorities", majorities, "each shard's nodes a majority of themselves"),
        ("five_decide", five, "a majority of five given nodes left"),
    ):
        max_killed_count = max_killed(odds, N, Fraction(99, 100))
        facts.say(f"{name}_most_99", f"{max_killed_count / N * 100:.1f}%", f"{what}: the most killed for 99%")
        facts.say(f"{name}_most_99_nodes", max_killed_count, "... nodes")
        at = ",".join(f"{float(odds(X)) * 100:.2f}%" for X in (max_killed_count, max_killed_count + 1))
        facts.say(f"{name}_most_99_odds", at, "... the odds with so many killed, and with one more")
        facts.say(f"{name}_kill_half", f"{float(odds(half)):.2f}", "... half killed")
    kept = float(keeps_at_least(home_counts(N, S), half, 1))
    facts.say("none_emptied_1600_kill_800", f"{kept:.0e}", "half killed: every shard keeps a node, none has to move")
    for name, n in (("all", N // G), ("one_a_shard", P)):
        gone = float(1 - (1 - all_killed(N, three, n)) ** G)
        facts.say(f"a_stages_logs_gone_{name}", f"{gone:.0e}" if gone < 1e-3 else f"{gone * 100:.0f}%", f"on {n} nodes")


def main() -> None:
    C, S = facts.SHARDS_PER_NODE, facts.layout()[2]
    N_LARGE, N_640 = S * 5, S * 2
    facts.print_heading(f"{S} shards, each node storing {C}; nodes drawn at random and killed at once")
    X = N_LARGE * 3 // 4  # three quarters
    facts.say(
        "finish_1600_kill_1200", f"{facts.odds(N_LARGE, C, X) * 100:.2f}%", "the request finishes (survival-odds)"
    )
    for N in (N_LARGE, N_640):
        m = facts.max_killed(N, C, 0.99)
        facts.say(f"most_killed_99_{N}", m, f"the most of {N} killed for 99% to finish (survival-odds)")
        facts.say(f"most_killed_99_{N}_share", f"{m / N * 100:.1f}%")
    kept = float(keeps_at_least(home_counts(N_LARGE, S), X, 1))
    # a node storing its own shard alone: every block one shard, so survival-odds of C = 1 counts the same
    assert f"{kept:.6e}" == f"{facts.odds(N_LARGE, 1, X):.6e}", "survival-odds says otherwise"
    facts.say(
        "none_emptied_1600_kill_1200",
        f"{kept:.1e}",
        "every shard keeps a node of its own: none has to move",
    )
    w = worst_block(N_LARGE, C, X)
    for j in (1, 2, 3):
        facts.say(
            f"worst_block_left_{j}_1600_kill_1200",
            f"{w[j - 1] * 100:.0f}%",
            f"of those that finish, the worst block left with {j}",
        )
    bounds(N_LARGE)
    compared(5)


if __name__ == "__main__":
    main()
