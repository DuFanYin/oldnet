"""Checkpoints: their copies, when one is completed, the steps computed again, the interval.

copies a step     n_c = sum over the shards of n_q, n_q the nodes of its home's block not on it
t_give            a giver's link up busy with its copies, the steps' values first (the plan's)
t_complete        lambda + t_give + 2 B / R + F / 2 + T (the plan's)
computed again    n <= E - 1 + ceil(t_complete / t_token)
a step again      t_re = max(the slowest stage's step, (the stages' steps and lambda) / J) (the plan's)
the interval      at the least: given and heard of before the next; at the most: its steps again no longer than
                  the rest of the pause (the plan's)
"""

import math

from . import facts, survival

# measured on the target layout (default settings): the first step again through every stage, each step after it, and a
# checkpoint of a short context completed
FIRST_AGAIN_S, STEP_AGAIN_S, COMPLETED_S = 7.1, 0.57, 4.3


def copies_a_step(k):
    G, P, S = facts.layout()
    N = S * k
    homes, blocks = survival.home_counts(N, S), survival.block_sizes(N, S, facts.STORE)
    st = survival.block_starts(S, facts.STORE)
    return sum(blocks[b] - homes[q] for b in range(len(st) - 1) for q in range(st[b], st[b + 1]))


def main():
    G, P, S = facts.layout()
    p = facts.plan()
    n, c = p.numbers, p.conditions
    facts.head(
        f"{G} x {P}, {S + 1} nodes, each storing {facts.STORE} shards; the largest checkpoint "
        f"{c['checkpoint_bytes'] / 1e6:.2f} MB"
    )
    facts.say("copies_a_step_k2", copies_a_step(2), "two nodes a shard")
    facts.say("give_s", f"{n['give_s']:.1f}")
    facts.say("complete_s", f"{n['complete_s']:.1f}")
    facts.say("again_most_steps", f"{n['E'] - 1 + math.ceil(n['complete_s'] / c['token_s']):.0f}")
    facts.say("recompute_step_s", f"{n['recompute_step_s']:.2f}", f"the plan's, J {p.in_flight}")
    facts.say("E_range", f"{n['E_least']:.0f}-{n['E_most']:.0f}")


if __name__ == "__main__":
    main()
