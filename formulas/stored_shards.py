"""The shards a node stores, c: what follows of it. c is a parameter (facts.SHARDS_PER_NODE is the research's value of
it); each number here is a function of c.

A node stores its home's block: the S homes cut into ceil(S / c) blocks of consecutive ones, as even as can be
(survival.block_starts). A block's k c nodes store the same shards.

  memory       the layout's two tables alone grow with c: of every node, the shards it stores, a tree's entry each; of
               every shard, the nodes that store it, a number each in a vector that has room for twice as many
               (Layout::memory_bytes). All else a node keeps of another's storage is a bit a shard, whatever c is: so
               many bytes a node and shard stored, (entry + 8) N c in all
  storage      the block's shards' weights, the whole tables of each stage that the block has a shard of and that reads
               tables (Layout::assigned_tables), a longest request's logs, and of each shard its snapshots with the
               partial sums pulled with them
  handed out   the same of every node, but the logs: what has to be brought to the nodes before the first request. The
               weights grow as c; the tables as the nodes whose block touches the stage: while the blocks part where
               the stages do, the stage's own nodes, whatever c is; past it, every node of the block
  survival     the most killed with which 99 in 100 finish (survival-odds), beside its two bounds: the nodes, N - S, and
               the weights, every block with a node left, which alone moves with c
  picked       the fewest nodes whose loss, picked by one who knows the layout, leaves a shard on no storage: the
               smallest block's
  pulls        of the shards left with no node, those that no node to spare stores: a block of c shards and m nodes left
               fills min(m, c) of them itself. How long the slowest block's take (link.pull_s)
  wiped        a storage wiped is full again (link.refilled_s), the tables of a node that has any besides

A layout of more than 32 shards a node is refused: a node says which of its layout's shards its storage lacks in 32 bits
(StorageDiff::missing_weights).
"""

from math import comb

from . import facts, link, memory, recovery, survival

VALUES = (8, 16, 32)
MOST = 32  # shards a node may store (make_block_layout)
# glibc on 64 bits: a std::set and a std::vector themselves, a set's entry of an int, an entry of what a storage holds
SET_BYTES, VECTOR_BYTES, ENTRY_BYTES, OBJECT_ENTRY_BYTES = 48, 24, 48, 80
SNAPSHOTS = 3  # of a shard in a storage: those kept (Snapshots::kept_count) and one on its way


def allocated_bytes(n: int) -> int:
    """what malloc takes for n bytes (protocol/base/memory.h)"""
    return max(32, (n + 8 + 15) // 16 * 16)


def blocks(c: int) -> list[range]:
    """the blocks of homes, a range of shards each"""
    starts = survival.block_starts(facts.layout()[2], c)
    return [range(a, b) for a, b in zip(starts, starts[1:], strict=False)]


# ---- memory


def tables_bytes(N: int, c: int) -> int:
    """On each node: the layout's two tables of who stores what (Layout::memory_bytes), and the node's own of what its
    storage holds (StoredObjects::max_memory_bytes)."""
    S = facts.layout()[2]
    total = N * SET_BYTES + S * VECTOR_BYTES
    # of the most shards and of one more that the node is on, the weights and the snapshots; and the tables
    tables = sum(stage["tables"] > 0 for stage in facts.plan().stages)
    total += ((max(map(len, blocks(c))) + 1) * (1 + SNAPSHOTS) + tables) * OBJECT_ENTRY_BYTES
    for block, nodes in zip(blocks(c), survival.block_sizes(N, S, c), strict=True):
        total += len(block) * (nodes * ENTRY_BYTES + allocated_bytes(2 * 4 * nodes))
    return total


# ---- storage


def block_bytes(block: range) -> tuple[float, float]:
    """(weights, tables) that a node of the block stores"""
    P, stages = facts.layout()[1], facts.plan().stages
    weights = sum(stages[q // P]["weights"] for q in block)
    return weights, sum(stages[g]["tables"] for g in sorted({q // P for q in block}))


def logs_bytes() -> float:
    """a longest request's logs, as the plan leaves room for them"""
    p = facts.plan()
    return p.settings["n_ctx"] * p.numbers["logs_token_bytes"]


def snapshots_bytes(c: int) -> float:
    """a longest request's snapshots in a storage of c shards, as the plan leaves room for them"""
    return facts.plan(shards_per_node=c).numbers["snapshots_bytes"]


def fullest(c: int = facts.SHARDS_PER_NODE) -> tuple[float, ...]:
    """(weights, tables, logs, snapshots) of the storage that holds the most"""
    return *max((block_bytes(b) for b in blocks(c)), key=sum), logs_bytes(), snapshots_bytes(c)


def handed_out(N: int, c: int) -> tuple[float, float, int]:
    """(weights, tables) of all the nodes' storages, and how many nodes store tables"""
    weights = tables = 0.0
    holders = 0
    for block, nodes in zip(blocks(c), survival.block_sizes(N, facts.layout()[2], c), strict=True):
        w, t = block_bytes(block)
        weights, tables, holders = weights + nodes * w, tables + nodes * t, holders + nodes * (t > 0)
    return weights, tables, holders


# ---- survival


def picked_kill(N: int, c: int) -> int:
    """the fewest nodes that hold every copy of a shard"""
    return min(survival.block_sizes(N, facts.layout()[2], c))


def least_for_most_survival(N: int) -> int:
    """the least c with which as many may be killed as with the most c"""
    most = facts.max_killed(N, MOST, 0.99)
    return next(c for c in range(1, MOST + 1) if facts.max_killed(N, c, 0.99) == most)


# ---- pulls


def vacated_mean(N: int, X: int) -> float:
    """the shards left with no node, on average, X of N killed"""
    S = facts.layout()[2]
    return S * comb(N - N // S, X - N // S) / comb(N, X)


def pulls(k: int, X: int, c: int) -> tuple[float, list[float]]:
    """X of S k nodes killed: the share of the vacated shards that are pulled; the slowest block's pull, (median, nine
    in ten)"""
    N = facts.layout()[2] * k
    mean, *times = recovery.pulls_storing(k, X / N, c)
    return mean / vacated_mean(N, X), times


def main() -> None:
    G, P, S = facts.layout()
    N = S * 5
    facts.print_heading(f"{G} x {P}; {N} nodes unless said")
    memory_bytes = facts.device()["memory"] * memory.MIB
    of = lambda c, k=5: facts.plan(k=k, shards_per_node=c).heaviest()
    for c in VALUES:
        for n in (S, N):
            more = of(c, n // S)["nodes"] - of(VALUES[0], n // S)["nodes"]
            assert more == tables_bytes(n, c) - tables_bytes(n, VALUES[0]), "the tables: the plan says otherwise"
    a_shard = (tables_bytes(N, 32) - tables_bytes(N, 8)) / 24 / N
    facts.say("table_bytes_a_node_and_shard", f"{a_shard:.0f}", "of the group's nodes, for each shard one stores")
    facts.say("least_for_most_survival", least_for_most_survival(N), "shards a node, and as many may be killed as ever")
    for k in (2, 3, 4):
        facts.say(f"least_for_most_survival_{S * k}", least_for_most_survival(S * k))
    for c in VALUES:
        facts.print_heading(f"each node storing {c}")
        say = lambda key, value, what="", c=c: facts.say(f"c{c}_{key}", value, what)
        say("tables_mib", memory.mib(tables_bytes(N, c)), "who stores what, on each node")
        say("peak_mib", memory.mib(of(c)["peak"]), "the heaviest node")
        say("left_mib", memory.mib(memory_bytes - of(c)["peak"]), "of its memory")
        say("nodes_most", memory.max_nodes(c=c), "with which the heaviest node still fits")
        parts = [x / 1e9 for x in fullest(c)]
        say("stored_gb", f"{sum(parts):.2f}", "the fullest storage")
        say("stored_parts_gb", ",".join(f"{x:.2f}" for x in parts), "weights, tables, a request's log, its snapshots")
        weights, tables, holders = handed_out(N, c)
        plain = min(sum(block_bytes(b)) for b in blocks(c)) / 1e9
        say("stored_plain_gb", f"{plain:.2f}", "the emptiest storage: weights alone")
        say("handed_out_tb", f"{(weights + tables) / 1e12:.2f}", "all the storages, the logs aside")
        say("handed_out_parts_tb", f"{weights / 1e12:.2f},{tables / 1e12:.2f}", "weights, tables")
        say("table_nodes", holders, "nodes that store the tables")
        down = facts.device()["link_down_mbit"] / 8 / 1e3
        say("handed_min", f"{sum(parts[:2]) / down / 60:.0f}", "minutes at the least to bring one node its fullest")
        say("most_killed_99", f"{facts.max_killed(N, c, 0.99) / N * 100:.1f}%", "for 99% to finish")
        weights_bound = survival.weights_most_killed(N, S, c)
        say("weights_most_killed_99", f"{weights_bound / N * 100:.1f}%", "... were S nodes not wanted")
        say("picked_kill", picked_kill(N, c), "nodes picked, and a shard is on no storage")
        for name, k, X in (("kill_1200", 5, 1200), ("kill_1280", 5, 1280), ("640_kill_320", 2, 320)):
            share, times = pulls(k, X, c)
            say(f"{name}_pulled", f"{share * 100:.0f}%", "of the shards vacated, pulled")
            none = survival.none_pulled(S * k, S, c, X)
            say(f"{name}_none_pulled", f"{none * 100:.0f}%", "of the kill sets survived: none")
            say(f"{name}_pull_s", ",".join(f"{a:.0f}" for a in times), "the slowest block's: median, nine in ten")
        say("refilled_s", f"{link.refilled_s(link.MAX_PROVIDERS, c):.0f}", "a storage wiped has its shards again")


if __name__ == "__main__":
    main()
