"""Memory: the most a node holds, item by item, and what is left of 200 MiB.

The items are the planning's (planning/budget.h; the protocol's own by max_memory_bytes, each by who holds it): the
weights, the KV cache, the requests' values (whole, of the steps protocol/serving/lane.h, max_steps_in_memory, names:
those asked ahead, those its storage has not written, those the log is filled with; the request and its
tokens), what of a step comes in pieces, the graphs, the network, what a node produces and reads for others and what
waits for its uplink, its tables that grow with the nodes, the ranges it pulls into its storage, what its compute side
holds of snapshots, the scratch, the rest of the process, the page tables. Here, the plan's numbers of the profile's
layout: a node of the heaviest stage.

Of these the tables and the sockets' buffers grow with the nodes, so the memory bounds how many there may be: the most
with which the plan still fits. The other layout weighed (facts.OTHER_DATA), of fewer and heavier shards, is here for
its heaviest node alone, of as many nodes.
"""

from . import facts, link

MIB = 2**20


def mib(n: float) -> str:
    return f"{n / MIB:.2f}"


def max_nodes(over: int = 100, c: int = facts.SHARDS_PER_NODE) -> int:
    """the most nodes, a whole number a shard (at most `over`) and each storing c shards, with which the heaviest node
    fits its memory"""
    memory = facts.device()["memory"] * MIB
    lo, hi = 1, over
    while lo < hi:
        k = (lo + hi + 1) // 2
        lo, hi = (k, hi) if facts.plan(k=k, shards_per_node=c).heaviest()["peak"] <= memory else (lo, k - 1)
    return lo * facts.layout()[2]


def other_heaviest(N: int) -> dict[str, float]:
    """the heaviest node of the other layout, of as many nodes"""
    S = facts.layout(facts.OTHER_DATA)[2]
    return facts.plan(k=N // S, data=facts.OTHER_DATA).heaviest()


def main() -> None:
    G, P, S = facts.layout()
    facts.print_heading(f"{G} x {P}, each node storing {facts.SHARDS_PER_NODE} shards, one lane; MiB")
    for k in (1, 2, 3, 4, 5):
        N = S * k
        h = facts.plan(k=k).heaviest()
        facts.say(f"peak_{N}_mib", mib(h["peak"]), "the heaviest node")
        facts.say(f"tables_{N}_mib", mib(h["nodes"]), "the tables that grow with the nodes")
        facts.say(f"network_{N}_mib", mib(h["network"]), "the network: the sockets' buffers")
    few, many = (facts.plan(k=k).heaviest() for k in (1, 5))
    for key, items in (("tables", ("nodes",)), ("whole", ("peak",))):
        more = sum(many[i] - few[i] for i in items) / 1024 / (S * 4)
        facts.say(f"a_node_more_{key}_kib", f"{more:.1f}", "for each node more of the group")
    N = max_nodes()
    facts.say("nodes_most", N, "with which the heaviest node still fits")
    facts.say("nodes_most_meetings", f"{link.gossip_link_share(N) * 100:.1f}%", "of a link up, so many nodes")
    h = few
    most, (g, p, _) = S * 5, facts.layout(facts.OTHER_DATA)
    memory = facts.device()["memory"] * MIB
    facts.say(f"left_{most}_mib", mib(memory - many["peak"]), "of the node's memory")
    heavier = other_heaviest(most)
    facts.say(f"other_peak_{most}_mib", mib(heavier["peak"]), f"the heaviest node of {g} x {p}")
    facts.say("shard_mib", f"{h['weights'] / MIB:.0f}", "its shard's weights")
    facts.say("other_shard_mib", f"{heavier['weights'] / MIB:.0f}", "... of the other layout's")
    facts.say(f"other_left_{most}_mib", mib(memory - heavier["peak"]), "... of its memory")
    facts.say("values_mib", mib(h["kept"] + h["flight"]), "the requests' values, whole and in pieces")
    facts.say("to_storage_mib", mib(h["to_storage"]), "on its way into the storage: ranges pulled, a snapshot saved")
    facts.say("snapshot_install_mib", mib(h["snapshot_install"]), "the snapshot that a KV cache is being made from")
    facts.say("serving_mib", mib(h["serving"]), "what a node makes and reads for others and what waits for its link up")


if __name__ == "__main__":
    main()
