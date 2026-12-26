"""The numbers a person chooses (protocol/base/settings.h, chosen) and the ranges the conditions leave each, as the plan
reckons them (planning/numbers.h): the failure timeout F, the poll period T. Of the target layout's 321
nodes, and of 1601: the oldest word of a node that is there bounds F from below, older with more nodes.
"""

from . import facts


def main():
    G, P, S = facts.layout()
    p = facts.plan()
    n = p.numbers
    facts.head(f"{G} x {P}, {S + 1} nodes unless said; each storing {facts.STORE} shards")
    facts.say("F_chosen_ms", f"{n['F_ms']:.0f}")
    facts.say("F_range_ms", f"{n['F_least_ms']:.0f}-{n['F_most_ms']:.0f}")
    m = facts.plan(k=5).numbers
    facts.say(f"F_range_{S * 5 + 1}_ms", f"{m['F_least_ms']:.0f}-{m['F_most_ms']:.0f}")
    facts.say("T_range_ms", f"{n['T_least_ms']:.0f}-{n['T_most_ms']:.0f}")


if __name__ == "__main__":
    main()
