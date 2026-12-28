"""The example: the device, the network and the layout the other sections' numbers are of, each said once.

the device, the network  as model-info --device gives them: rates, latencies, sizes
what follows of them     how many nodes a downlink takes ranges of at once (what an uplink carries, so many times);
                         what a datagram has room for
the layout               a shard's weights, the least and the most over the stages, and what the fullest storage holds
                         by the layout: its shards' weights, its stage's tables, a longest request's log; and how many
                         shards more it has room for (a shard pulled is never dropped), each as heavy as the heaviest
"""

from . import facts, link

MIB, GIB = 2**20, 2**30


def stored_gb():
    """(weights, tables, logs) of the fullest storage: a node's that stores the tables, and with them its block's
    shards, all of the first stage (a block is less than a stage)"""
    p = facts.plan()
    first = p.stages[0]
    logs = p.settings["n_ctx"] * p.numbers["logs_token_bytes"]
    return facts.SHARDS_PER_NODE * first["weights"] * MIB / 1e9, p.tables_gib[0] * GIB / 1e9, logs / 1e9


def shards_besides():
    """the shards the fullest storage has room for besides"""
    heaviest = max(s["weights"] for s in facts.plan().stages) * MIB / 1e9
    return int((facts.device()["storage_gb"] - sum(stored_gb())) / heaviest)


def main():
    d, (G, P, S) = facts.device(), facts.layout()
    f, s = link.fmt(), link.settings()
    facts.print_heading(f"{facts.DEVICE}; {G} x {P}, {S} shards, each node storing {facts.SHARDS_PER_NODE}")
    facts.say("up_mb_s", f"{d['link_up_mbit'] / 8:.1f}", "a link up, MB/s")
    facts.say("down_mb_s", f"{d['link_down_mbit'] / 8:.1f}", "a link down, MB/s")
    facts.say("delay_ms", f"{d['link_delay_ms']:.0f}", "a datagram's way, its jitter besides")
    facts.say("trip_ms", f"{link.one_way_delay_s() * 1e3:.0f}", "... at its longest")
    facts.say("storage_mb_s", f"{d['storage_mbs']:.0f}", "the storage, reads and writes together, MB/s")
    facts.say("storage_access_ms", d["storage_ms"], "... before an access's first byte")
    facts.say("storage_gb", f"{d['storage_gb']:.0f}")
    facts.say("memory_mib", f"{d['memory']:.0f}")
    facts.say("instruction_ns", f"{d['core'][2] / 1e3:.1f}", "an instruction of the protocol's on the core")
    providers = int(d["link_down_mbit"] / d["link_up_mbit"])
    assert providers == link.MAX_PROVIDERS, "how many give at once: the link's section says otherwise"
    facts.say("providers", providers, "how many links up a link down takes")
    facts.say("range_kib", f"{s['range_kb']:.0f}", "a range of weights, and what the storage does at a time")
    facts.say("datagram_bytes", f"{f['min_mtu'] - f['ip_udp_header_bytes']:.0f}", "what a datagram has room for")
    weights = [x["weights"] * MIB / 1e6 for x in facts.plan().stages]
    facts.say("shard_mb", f"{min(weights):.0f}-{max(weights):.0f}", "a shard's weights, by stage")
    parts = stored_gb()
    facts.say("stored_gb", f"{sum(parts):.2f}", "what the fullest storage holds by the layout")
    facts.say("stored_parts_gb", ",".join(f"{x:.2f}" for x in parts), "its shards, its tables, a longest request's log")
    facts.say("shards_besides", shards_besides(), "the shards it has room for besides")


if __name__ == "__main__":
    main()
