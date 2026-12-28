# spec/decisions/shard-storage/

`ShardStorage.tla` checks which shards' weights the nodes' storages hold, and what goes by it: which node goes to a shard no node is on, and of whom a node pulls the weights it lacks. There is no request in it. `../log-replay-partial-view/LogReplayPartialView.tla` has the request; there a node on a shard has its weights at once. This model says when that may be taken for granted: when each shard's weights also stay in the storage of a node that is running, every shard comes to have a node on it that has its weights.

## The model

There is no time and no messages:

- `stored_shards[n]` is the shards whose weights node `n`'s storage holds: at the start its home's, as the layout has it, and any others, pulled before. It outlives a kill and is lost when the storage is wiped.
- `current_shard[n]` is the shard `n` is on.
- `heard_report[n]` is what `n` was last heard to say of itself (`ReportOf`): the shard it is on, and all that its storage holds; or that it is taken as failed. It may be old.

Every node comes to hear what every other says of its storage: that is the roster's to bring about (`Listed`, `../../exchange/roster/`), and is taken for granted here. A node may have pulled a shard, left it since and hold the last copy, so who lacks the weights asks whoever says it holds them, whatever the layout says and wherever that one is.

| action | what it does |
|---|---|
| `HearReport(n)`, `DeclareFailed(n)` | `n`'s word is heard as it is now; a node that is down is taken as failed |
| `PullWeights(n)` | `n`'s storage lacks its shard's weights, and a node says it holds them, is running and does: they come into `n`'s storage, and are loaded from there |
| `FillVacantShard(n, q)` | `n`, which can be spared (`CanBeSpared`: one of a lower id is on its shard), goes by itself to `q`, which no believed node is on, if it is paired with it and one of a lower id that is running answers it that it is on `n`'s shard (`IsConfirmed`; that a word from before the pair does not count, and what comes of one that answers and is killed then, is `../vacant-shards/`'s): all the pairs of a node that can be spared and a shard with no node stand in one order (`PairOrder`) and are taken from the first down, each node and each shard once. First come the pairs where the node has the shard's weights already, then those that leave a node with its own shard's weights behind. It does not ask whether the world is feasible |
| `Kill(n)`, `Restart(n)`, `Wipe(n)`, `Misjudge(n)` | at most `MaxKills`, `MaxRestarts`, `MaxWipes`, `MaxMisjudgements` times. A node restarts on its home shard; a storage is wiped with its node running or down; a node that is running is taken as failed until it is heard again |

Every action but the faults is weakly fair.

Taken for granted:

- what a running node goes on holding comes to one that lacks it (`Fetched`, `../../exchange/fetch/`). That needs a node's word to be true when it is said, so a node must know at once that its storage was wiped: otherwise a value nobody holds is taken as held and never produced again, which is `../log-replay/`'s to show (its variant that drops a value before it is written), and is not seen here;
- a pull that waits its turn is late, not lost. What a node pulls of its shard's weights goes ahead of others' only as the first copy of that shard's (no node there has them, and none of a lower id is there); every other pull is for one copy more, of a lower class (`Fetched` of such a value). `FilledInTheEnd` is about the first copy, and asks nothing of the order: `PullWeights` is fair for each node whether it takes itself for the first or not, so a node that does not, by an old word of one of a lower id, has them later all the same;
- a word is heard at once by all: what comes of nodes that each have a roster of their own is `../vacant-shards/`'s.

Not modelled: the tables some stages' steps read (a world is feasible only while a storage of a running node has them, but a node on such a shard need not: a step's rows are a value, taken of one that has them); a storage that is full; and time: a shard's weights take minutes to pull where a value takes none, and what the order of the pairs spares of it is not counted.

## Properties

| property | kind | what it says |
|---|---|---|
| `FilledInTheEnd` | liveness | if the world stays feasible from some time on, every shard is filled from some time on. Feasible (`Feasible`): as many nodes are running as there are shards, and each shard's weights are in the storage of one of them. Filled (`AllFilled`): a node on it is running and has its weights |
| `MovesEnd` | liveness | there are finitely many moves, feasible world or not: what a move in vain costs is the move |

## Worlds

Each checks `FilledInTheEnd` and `MovesEnd`.

| world | what it is |
|---|---|
| `3-nodes-2-shards` | 3 nodes, 2 shards; one kill, one restart, two storages wiped, one misjudgement: as many nodes as shards are left after the kill |
| `4-nodes-2-shards` | 4 nodes, 2 shards; two kills, one restart, one storage wiped, one misjudgement: a shard is left without a node, and one goes there |
| `4-nodes-3-shards` | 4 nodes, 3 shards; one kill, one restart, one storage wiped: a storage may hold two shards besides the layout's |

### Why a node asks for no feasible world

It need not know whether the world is feasible, and could not be sure of it. Once every word is heard, a world that stays feasible is filled all the same; in one that is not, what it does in vain is a move, and those come to an end (`MovesEnd`): a node goes only if one of a lower id answers that it is on its shard, to a shard no node says it is on.

## Broken variants

In `broken/ShardStorageBroken.tla` (which extends `ShardStorage`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `reports-one-extra-shard-only` | `4-nodes-3-shards` | `ReportedShards <- ReportsOneShardBesidesHome`: a node says one alone of the shards its storage holds besides the layout's | `FilledInTheEnd` violated: the last copy is one its node does not say it has |
| `storage-judged-by-layout` | `3-nodes-2-shards` | `HeardStoredShards <- HeardStoredShardsByLayout`: a storage is taken to hold what the layout has it hold, whatever its node says | `FilledInTheEnd` violated: a copy that was pulled is never counted nor asked for |
| `leaves-with-none-staying` | 4 nodes, 3 shards, one kill | `CanBeSpared <- AlwaysSpared`, `IsConfirmed <- AlwaysConfirmed`: a node leaves its shard for another whether or not one stays there | `FilledInTheEnd` violated: a shard is filled by emptying another, for ever |
| `leaves-with-none-staying-for-ever` | the same | the same, looked at from what it costs | `MovesEnd` violated: nodes go on moving between two shards for ever |

## Results

TLC, breadth first, 4 workers on 2 cores. No violation in the worlds, each checked whole; each broken variant is caught.

| configuration | distinct states | depth | time |
|---|---:|---:|---:|
| `3-nodes-2-shards` | 20,777 | 16 | 4 s |
| `4-nodes-2-shards` | 91,461 | 19 | 10 s |
| `4-nodes-3-shards` | 74,426 | 11 | 9 s |
| `reports-one-extra-shard-only` (broken) | 57,416 | 6 | |
| `storage-judged-by-layout` (broken) | 16,752 | 9 | |
| `leaves-with-none-staying` (broken) | 3,440 | 6 | |
| `leaves-with-none-staying-for-ever` (broken) | 3,440 | 6 | |

A broken variant's depth is the states of its counterexample.

## Running

```
docker exec -w $PWD oldnet spec/run.sh decisions/shard-storage/worlds/4-nodes-2-shards -lncheck final
docker exec -w $PWD oldnet spec/run.sh decisions/shard-storage/broken/storage-judged-by-layout
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`. `-lncheck final` checks liveness once, at the end, and not every minute as well.
