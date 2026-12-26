"""Memory: the most a node holds, item by item, and what is left of 200 MiB.

The items are the planning's (planning/budget.h; the protocol's own by Node::held_most, each by who holds it): the
weights, the KV cache, the requests' values (whole, of the steps protocol/serving/run.h, steps_held_most, names: the one
computed and the next, one its storage has not written, those the log is filled with; the request and its tokens), what
of a step comes in pieces, the graphs, the network, the checkpoints in memory (L (C + 3) B), what a node makes and reads
for others and what waits for its link up, its tables that grow with the nodes, the ranges it pulls into its storage,
the scratch, the rest of the process, the page tables. Here, the plan's numbers of the profile's layout: a node of the
heaviest stage.
"""

from . import facts


def main():
    G, P, S = facts.layout()
    facts.head(f"{G} x {P}, each node storing {facts.STORE} shards, one lane; MiB")
    for k in (1, 2, 3, 4, 5):
        N = S * k + 1
        h = facts.plan(k=k).heaviest()
        facts.say(f"peak_{N}_mib", f"{h['peak']:.2f}", "the heaviest node")
        facts.say(f"tables_{N}_mib", f"{h['nodes']:.2f}", "the tables that grow with the nodes")
        facts.say(f"network_{N}_mib", f"{h['network']:.2f}", "the network: the sockets' buffers")
    h = facts.plan().heaviest()
    facts.say("values_mib", f"{h['kept'] + h['flight']:.2f}", "the requests' values, whole and in pieces")
    facts.say("pulled_mib", f"{h['pulled']:.2f}", "the ranges pulled into the storage, on their way and to be written")
    facts.say("checkpoints_mib", f"{h['checkpoints']:.2f}", "the checkpoints in memory")
    facts.say(
        "serving_mib", f"{h['serving']:.2f}", "what a node makes and reads for others and what waits for its link up"
    )


if __name__ == "__main__":
    main()
