# The optimizations

The rules of the other documents are enough: with every optimization off, each request completes with the same tokens. An optimization saves time or bytes, and is held to one condition. **It may change an order, whom to ask first, when something is said, or whether something more is sent. It may not change a value, or let a node go on without something that it needs.** So when an optimization is wrong about the future, the plain rule that it stands in for still brings the value, only later.

Each is told here by the plain rule it replaces, the fact about the devices that makes that rule slow, and what holds when it fails.

## Kept asks

- **The plain rule.** A value is asked of nodes that may hold it. If none does yet, the ask is repeated every retry interval.
- **What is slow about it.** The network's delay is long compared with a step's computation. A value that is asked for once it exists arrives a round trip after it was produced, or later, and a step has several all-reduces, one after another.
- **Instead.** An ask may be left with the node that will produce the value. That node keeps it, and sends the value the moment it has it. Asks go out some steps ahead (`fetch_ahead_steps`), so a value costs one delay. The asker repeats all the asks that it has left with one node in a single word, their count and a digest, once per refresh interval.
- **When it is wrong.** That a node will produce a value is a forecast. A known holder is still asked first, and while an ask waits, the asker goes on looking for another holder. A kept ask that is not repeated expires. If the producer fails, the value is asked of others as by the plain rule.
- **In the code.** `protocol/optimize/kept_asks.h`, attached to the core by the two interfaces in `protocol/exchange/hooks.h`. Setting `kept_asks`.

## Slices of an all-reduce

- **The plain rule.** Each node sends its whole partial sum to every other shard of its stage.
- **What is slow about it.** An uplink then carries as many partial sums as the stage has other shards, and uplinks are the slowest links there are.
- **Instead.** The all-reduce is done in two rounds. The node of rank `r` gets slice `r` of every partial sum and adds them up, then gives that slice of the sum to the others. The uplink carries about two partial sums whatever the number of shards, at the price of one more delay. `is_slicing_sooner` (`protocol/base/allreduce_load.h`) compares the two for each all-reduce.
- **When it fails.** A slice is a value like any other, with a name. If the node that adds up a slice is gone, another node of its shard or a holder of the whole sum gives it.
- **The whole group's choice.** It decides which values exist, so all nodes must decide alike: the setting is part of the group's identity. A slice must be asked for before it is produced, so slices need kept asks. Setting `allreduce_slices`.

## Parity

- **The plain rule.** A lost piece is asked for again after a retry interval.
- **What is slow about it.** A step takes many datagrams, and it waits for the last of them. Even with few losses, some step often waits a retry interval for a single piece.
- **Instead.** After each group of pieces the provider sends one more, their xor. A receiver that lacks one piece of the group rebuilds it. How many pieces a parity covers follows from the loss that the nodes plan for (`Timing::max_parity_group`).
- **When it fails.** If two pieces of a group are lost, they are asked for again. To the core, a rebuilt piece is a piece that arrived.
- **In the code.** `protocol/transport/pieces.h`, `uplink.h`. It is a number that the uplink is given. Setting `parity`.

## Snapshots of the KV cache

- **The plain rule.** A node that comes to a shard replays the request's steps from the first.
- **What is slow about it.** The replay grows with the request. A long request that loses a shard late would wait for minutes of replay.
- **Instead.** After every so many steps, each node on a shard saves its KV cache as a value in its storage, and the nodes that store the shard's weights pull a copy. Whoever comes next goes on from the latest one. The latest two are kept, because the newest may not have been copied everywhere.
- **When it fails.** A node without a snapshot, or whose log is not whole up to it, replays from an earlier one or from the start.
- **What it costs.** The copies go over the same uplinks as the steps, at the lowest priority but where a node's own shard waits for one. How often to save is a balance between the replay it spares and the bytes it moves. `formulas/churn.py` and `formulas/snapshot_cost.py` work it out.
- **In the code.** `protocol/optimize/snapshots.h` decides which steps are saved, who pulls and what is dropped. Installing one is the core's (`RequestRun::install_snapshot`), because it decides from which step a node goes on. Setting `snapshot_every` (0: none), for the whole group.

## Seeing what one brings

Each has a setting, and any run takes `--set NAME=VALUE`. The simulator is the cheapest place to compare:

```bash
docker exec oldnet ./build/simulate --stages 4 --shards-per-stage 4 --replication 2 --n-gen 12 --set kept_asks=0
```

`kept_asks=0` turns slices off too. A node's event counts say what the optimizations did (`optimization_words`, `protocol/node/node.h`), and the oracle checks that one that is off did nothing.
