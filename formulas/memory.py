"""Memory: the most a node holds, item by item, and the steps that fit 200 MiB.

The items are the planning's (planning/budget.h; the protocol's own in protocol/memory.cpp, an item a function): the
weights, the KV cache, the values kept and in flight (K + J steps of them), the graphs, the network, the checkpoints in
memory (L (C + 3) B), what a node makes for others and what waits for its link up, its tables that grow with the nodes,
the ranges it pulls into its storage, the scratch, the rest of the process, the page tables. The plan takes the steps in
flight that fit with one kept, then the steps kept that fit. Here, the plan's numbers of the profile's layout: a node of
the heaviest stage.
"""

from . import facts

BIG = 1 << 20  # MiB: a memory no plan fills, to see the items as set


def per_step_mib():
    """What one step more kept takes on the heaviest stage."""
    one = facts.plan(sets=("retention_steps=1", "steps_in_flight=1"), mem_mb=BIG).heaviest()["peak"]
    two = facts.plan(sets=("retention_steps=2", "steps_in_flight=1"), mem_mb=BIG).heaviest()["peak"]
    return two - one


def main():
    G, P, S = facts.layout()
    facts.head(f"{G} x {P}, each node storing {facts.STORE} shards, one lane; MiB")
    facts.say("per_step_mib", f"{per_step_mib():.2f}", "a step more kept or in flight, the heaviest stage")
    for k in (1, 2, 3, 4, 5):
        N = S * k + 1
        fit = facts.plan(k=k, sets=("steps_in_flight=999", "retention_steps=1"))
        facts.say(f"steps_fit_{N}", fit.in_flight + fit.kept, "the steps in flight and kept that fit 200 MiB")
        p = facts.plan(k=k)
        facts.say(f"in_flight_kept_{N}", f"{p.in_flight}/{p.kept}", "what the plan gives of J 24, K 7")
        h = p.heaviest()
        facts.say(f"tables_{N}_mib", f"{h['nodes']:.2f}", "the tables that grow with the nodes")
        facts.say(f"network_{N}_mib", f"{h['network']:.2f}", "the network: the sockets' buffers")
    h = facts.plan().heaviest()
    facts.say("pulled_mib", f"{h['pulled']:.2f}", "the ranges pulled into the storage, on their way and to be written")
    facts.say("checkpoints_mib", f"{h['checkpoints']:.2f}", "the checkpoints in memory")
    facts.say("serving_mib", f"{h['serving']:.2f}", "what a node makes for others and what waits for its link up")
    old = facts.plan(sets=("steps_in_flight=24", "retention_steps=7"), mem_mb=BIG).heaviest()
    facts.say("peak_J24_K7_mib", f"{old['peak']:.2f}", "the heaviest node with J 24 and K 7, no memory said")


if __name__ == "__main__":
    main()
