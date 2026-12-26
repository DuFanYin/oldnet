# spec/2-decisions/storage/

`Storage.tla` checks which shards' weights the nodes' storages hold, and what goes by it: which node is assigned to a shard nobody serves, and of whom a node pulls the weights it lacks. There is no request in it. `../whole/Whole.tla` has the request; there a node on a shard has its weights at once. This model says when that may be taken for granted: when each shard's weights also stay in the storage of a node that is up, every shard comes to have a node on it that has its weights.

## The model

There is no time and no messages:

- `store[n]` is the shards whose weights node `n`'s storage holds: at the start its home's, as the layout has it, and any others, pulled before. It outlives a stop and is lost when the storage is emptied.
- `shard[n]` is the shard `n` is on. A node in `role` holds the coordinator's role and is on no shard.
- `said[n]` is what `n` was last heard to say of itself (`Word`): the shard it is on, or that it holds the role, and all that its storage holds; or that it is taken as absent. It may be old.

Every node comes to hear what every other says of its storage: that is the roster's to bring about (`Listed`, `../../4-exchange/roster/`), and is taken for granted here. A node may have pulled a shard, left it since and hold the last copy, so who lacks the weights asks whoever says it holds them, whatever the layout says and wherever that one is.

| action | what it does |
|---|---|
| `Hear(n)`, `DeclareAbsent(n)` | `n`'s word is heard as it is now; a node that is down is taken as absent |
| `Take(n)` | `n`'s storage lacks its shard's weights, and a node says it holds them, is up and does: they come into `n`'s storage, and are loaded from there |
| `TakeOver(n)` | no coordinator is heard: a node that can be spared (`Spared`: one of a lower id is on its shard) takes the role |
| `StepDown(c)` | a coordinator hears one of a greater id: it is on its shard again |
| `Assign(c, n, q)` | coordinator `c` sends `n`, which can be spared, to `q`, which no believed node is on. It does not ask whether the world is feasible |
| `Stop(n)`, `Restart(n)`, `Wipe(n)`, `Misjudge(n)` | at most `F`, `RS`, `WP`, `MJ` times. A node starts again on its home shard; a storage is emptied with its node up or down; a node that is up is taken as absent until it is heard again |

Every action but the faults is weakly fair.

Taken for granted:

- what an up node goes on holding comes to one that lacks it (`Taken`, `../../4-exchange/taking/`). That needs a node's word to be true when it is said, so a node must know at once that its storage was emptied: otherwise a value nobody holds is taken as held and never made again, which is `../keep/`'s to show (its variant that lets a value go before it is written), and is not seen here;
- a word is heard at once by all;
- a wish of the coordinator's and the move it leads to are one action.

Not modelled: the tables some stages' steps read (a world is feasible only while a storage of an up node has them, but a node on such a shard need not: a step's rows are a value, taken of one that has them); a storage that is full; and time: a shard's weights take minutes to pull where a value takes none, and which node is sent is left open (one whose storage holds the shard pulls nothing).

## Properties

| property | kind | what it says |
|---|---|---|
| `Live` | liveness | if the world stays feasible from some time on, every shard is served from some time on. Feasible (`Feasible`): as many nodes are up as there are shards and one more, and each shard's weights are in the storage of one of them. Served (`AllServed`): a node on it is up and has its weights |
| `MovesEnd` | liveness | a node is assigned finitely many times, feasible world or not: what a move in vain costs is the move |

## Worlds

Each checks `Live` and `MovesEnd`.

| world | what it is |
|---|---|
| `n3s2` | 3 nodes, 2 shards; one stop, one restart, two storages emptied, one misjudgement. No node to spare: none is ever assigned |
| `n4s2` | 4 nodes, 2 shards; two stops, one restart, one storage emptied, one misjudgement: a shard is left without a node, and one is assigned |
| `n4s3` | 4 nodes, 3 shards; one stop, one restart, one storage emptied: a storage may hold two shards besides the layout's. None is ever assigned here either |

### Why a coordinator asks for no feasible world

It need not know whether the world is feasible, and could not be sure of it. Once every word is heard, a world that stays feasible is served all the same; in one that is not, what it does in vain is a move, and those come to an end (`MovesEnd`): a node is sent only if one of a lower id stays on its shard, to a shard no node says it is on. A coordinator that does look moves less while the world is not feasible, and serves nothing more: checked so before, on these three worlds, `Live` held alike.

## Broken variants

In `broken/StorageBroken.tla` (which extends `Storage`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `says-one-besides` | `n4s3` | `Says <- SaysOneBesides`: a node says one alone of the shards its storage holds besides the layout's | `Live` violated: the last copy is one its node does not say it has |
| `storage-by-layout` | `n3s2` | `StoreOf <- StoreByLayout`: a storage is taken to hold what the layout has it hold, whatever its node says | `Live` violated: a copy that was pulled is never counted nor asked for |
| `leave-any-shard` | 3 nodes, 2 shards, no fault | `Spared <- SparedAlways`: a node leaves its shard, for another or for the role, whether or not one stays there | `Live` violated: a shard is filled by emptying another, for ever |
| `leave-any-shard-for-ever` | the same | the same, looked at from what it costs | `MovesEnd` violated: nodes 0 and 1 swap shards for ever |

That a coordinator steps down has its variant in `../../3-role/succession/` (`step-down-never`).

## Results

TLC, breadth first, 16 workers, `-lncheck final`. No violation in the worlds, each checked whole; each broken variant is caught.

| configuration | distinct states | depth | time |
|---|---:|---:|---:|
| `n3s2` | 18998 | 12 | 1 s |
| `n4s2` | 456230 | 20 | 14 s |
| `n4s3` | 90907 | 9 | 6 s |
| `says-one-besides` (broken) | 72270 | 6, and nothing more happens | 3 s |
| `storage-by-layout` (broken) | 15881 | 9, and nothing more happens | 1 s |
| `leave-any-shard` (broken) | 948 | a loop | under 1 s |
| `leave-any-shard-for-ever` (broken) | 948 | a loop | 1 s |

A broken variant's depth is the states of its counterexample.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/storage/worlds/n4s2 -lncheck final
docker exec -w $PWD oldnet spec/run.sh 2-decisions/storage/broken/storage-by-layout
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`. `-lncheck final` checks liveness once, at the end, and not every minute as well.
