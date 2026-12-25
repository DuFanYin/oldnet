"""The numbers a person chooses (protocol/base/settings.h, chosen) and the ranges the conditions leave each, as the plan
reckons them (planning/numbers.h): the failure timeout F, the poll period T, the steps in flight J, the steps kept K,
the checkpoint interval E. Of the target layout's 321 nodes, and of 1601, where the coordinator's round bounds F from
below (its core charged the device's cost a message, or the protocol's work a message as the profile counts it).
"""

from . import facts


def main():
    G, P, S = facts.layout()
    p = facts.plan()
    n = p.numbers
    facts.head(f"{G} x {P}, {S + 1} nodes unless said; each storing {facts.STORE} shards")
    facts.say("F_chosen_ms", f"{n['F_ms']:.0f}")
    facts.say("F_range_ms", f"{n['F_least_ms']:.0f}-{n['F_most_ms']:.0f}")
    for name, core in (("", None), ("_protocol", facts.protocol_core())):
        m = facts.plan(k=5, core=core).numbers
        facts.say(f"F_range_{S * 5 + 1}_ms{name}", f"{m['F_least_ms']:.0f}-{m['F_most_ms']:.0f}")
    facts.say("T_range_ms", f"{n['T_least_ms']:.0f}-{n['T_most_ms']:.0f}")
    facts.say("J_most", f"{n['J_fill']:.0f}", "a pipeline full")
    facts.say("K_range", f"{n['K_least']:.0f}-{n['K_most']:.0f}")
    facts.say("E_range", f"{n['E_least']:.0f}-{n['E_most']:.0f}")


if __name__ == "__main__":
    main()
