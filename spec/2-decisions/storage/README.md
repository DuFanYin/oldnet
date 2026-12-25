# spec/2-decisions/storage/

`Storage.tla` checks which shards' weights the nodes' storages hold, and what goes by it: whether the world is feasible, which node is assigned to a shard nobody serves, and of whom a node pulls the weights it lacks. There is no request in it. `../integrated/Integrated.tla` and `../lanes/Lanes.tla` have the request; there a node assigned to a shard has its weights at once, and a world is feasible once enough nodes are up. This model says when that may be taken for granted: when each shard's weights also stay in the storage of a node that is up, every shard comes to have a node on it that has its weights.

## The model

There is no time and no messages:

- `store[n]` is the shards whose weights node `n`'s storage holds: at the start its home's, as the layout has it, and any others, pulled before. It outlives a stop and is lost when the storage is emptied.
- `shard[n]` is the shard `n` is on. A node in `role` holds the coordinator's role and is on no shard.
- `said[n]` is what `n` was last heard to say of itself (`Word`): the shard it is on, or that it holds the role, and all that its storage holds; or that it is taken as absent. It may be old.
- `told[n]` is the nodes a coordinator told `n` of: those that say they hold its shard's weights and are not among the layout's.

Who hears whom is the point of it. A coordinator hears every node, and counts each storage when it judges the world feasible. A node that lacks its shard's weights hears few (`Hears`): the nodes the layout has hold them, those on its shard, the coordinator, and the ones it was told of. A node may have pulled a shard, left it since and hold the last copy. The coordinator counts that copy, so it must also tell of it.

| action | what it does |
|---|---|
| `Hear(n)`, `DeclareAbsent(n)` | `n`'s word is heard as it is now; a node that is down is taken as absent |
| `Tell(c, n)` | coordinator `c` tells `n`, whose storage lacks its shard's weights, who holds them besides the layout's nodes |
| `Take(n)` | a node `n` hears says it holds them, is up and does: they come into `n`'s storage, and are loaded from there |
| `TakeOver(n)` | no coordinator is heard: a node that can be spared (`Spared`: one of a lower id is on its shard) takes the role |
| `StepDown(c)` | a coordinator hears one of a greater id: it is on its shard again |
| `Assign(c, n, q)` | coordinator `c`, to which what it hears of is feasible (`FeasibleTo`), sends `n`, which can be spared, to `q`, which no believed node is on |
| `Stop(n)`, `Restart(n)`, `Wipe(n)`, `Misjudge(n)` | at most `F`, `RS`, `WP`, `MJ` times. A node starts again on its home shard; a storage is emptied with its node up or down; a node that is up is taken as absent until it is heard again |

Every action but the faults is weakly fair.

Taken for granted:

- what an up node goes on holding comes to one that lacks it and hears that node (`Taken`, `../../4-exchange/taking/`). That needs a node's word to be true when it is said, so a node must know at once that its storage was emptied: otherwise a value nobody holds is taken as held and never made again, which is `../keep/`'s to show (its variant that lets a value go before it is written), and is not seen here;
- a word is heard at once by all that hear it, and a node hears every other on its shard, those of another home too;
- a wish of the coordinator's and the move it leads to are one action.

Not modelled: the tables some stages' steps read (a world is feasible only while a storage of an up node has them, but a node on such a shard need not: a step's rows are a value, taken of one that has them); a storage that is full; what a node hears of its neighbours on other shards, on which nothing here relies; what keeps a node on its shard for a request (`Integrated`, `Lanes`).

## Properties

| property | kind | what it says |
|---|---|---|
| `Live` | liveness | if the world stays feasible from some time on, every shard is served from some time on. Feasible (`Feasible`): as many nodes are up as there are shards and one more, and each shard's weights are in the storage of one of them. Served (`AllServed`): a node on it is up and has its weights |
| `NoVainMove` | action | a node is assigned in a world that is not feasible only while something of that world is not heard yet |
| `MovesEnd` | liveness | a node is assigned finitely many times, feasible world or not: what a move in vain costs is the move |

## Worlds

The three first check `Live` and `NoVainMove`.

| world | what it is |
|---|---|
| `n3s2` | 3 nodes, 2 shards; one stop, one restart, two storages emptied, one misjudgement. No node to spare: none is ever assigned |
| `n4s2` | 4 nodes, 2 shards; two stops, one restart, one storage emptied, one misjudgement: a shard is left without a node, and one is assigned |
| `n4s3` | 4 nodes, 3 shards; one stop, one restart, one storage emptied: a storage may hold two shards besides the layout's. None is ever assigned here either |
| `n3s2-unchecked`, `n4s2-unchecked`, `n4s3-unchecked` | the same three, with a coordinator that looks at no feasibility and assigns whatever it hears of (`FeasibleTo <- FeasibleAlways`); they check `Live` and `MovesEnd` |

### A coordinator that looks at no feasibility

`Assign` asks first that what the coordinator hears of be feasible (`FeasibleTo`). Without it `Live` and `MovesEnd` still hold in the three worlds, checked whole. Once every word is heard, `FeasibleTo(c)` is `Feasible` (a node says all its storage holds, and only a node that is down is taken as absent for good), so a world that stays feasible is served the same way; what the look adds is fewer moves while the world is not feasible, and those moves are finitely many without it: a node is sent only if a node of a lower id stays on its shard, to a shard no node says it is on. `NoVainMove` says the look again, so it fails without it (`assign-whatever-is-heard`); `MovesEnd` is what a vain move costs, and the variant that lets a node leave a shard nobody stays on breaks it.

## Broken variants

In `broken/StorageBroken.tla` (which extends `Storage`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `tell-none` | `n3s2` | `Holders <- HoldersNone`: a coordinator tells a node of no one | `Live` violated: the last storage with a shard's weights is that of a node on another shard. The coordinator counts it, and the node that lacks them asks nobody |
| `says-one-besides` | `n4s3` | `Says <- SaysOneBesides`: a node says one alone of the shards its storage holds besides the layout's | `Live` violated: the last copy is one its node does not say it has |
| `storage-by-layout` | `n3s2` | `StoreOf <- StoreByLayout`: a storage is taken to hold what the layout has it hold, whatever its node says | `Live` violated: a copy that was pulled is never counted nor asked for |
| `leave-any-shard` | 3 nodes, 2 shards, no fault | `Spared <- SparedAlways`: a node leaves its shard, for another or for the role, whether or not one stays there | `Live` violated: a shard is filled by emptying another, for ever |
| `assign-whatever-is-heard` | `n4s2` | `FeasibleTo <- FeasibleAlways` | `NoVainMove` violated |
| `leave-any-shard-unchecked` | 3 nodes, 2 shards, no fault, `FeasibleTo <- FeasibleAlways` | `Spared <- SparedAlways` | `MovesEnd` violated: nodes 0 and 1 swap shards for ever |

That a coordinator steps down has its variant in `../../3-role/succession/` (`step-down-never`).

## Results

TLC, breadth first, 16 workers on a machine busy with other work (`n4s2` has also taken 1 min 29 s). No violation in the worlds, each checked whole; each broken variant is caught.

| configuration | distinct states | depth | time |
|---|---:|---:|---:|
| `n3s2` | 22664 | 15 | 14 s |
| `n4s2` | 585552 | 21 | 3 min 32 s |
| `n4s3` | 96090 | 11 | 30 s |
| `tell-none` (broken) | 17082 | 7, and nothing more happens | 8 s |
| `says-one-besides` (broken) | 75911 | 5, and nothing more happens | 22 s |
| `storage-by-layout` (broken) | 15881 | 8, and nothing more happens | 7 s |
| `leave-any-shard` (broken) | 1019 | 14, back to 7 | 3 s |
| `assign-whatever-is-heard` (broken) | 50404 | 7 | 5 s |
| `n3s2-unchecked` | 22664 | 15 | 4 s |
| `n4s2-unchecked` | 585764 | 21 | 44 s |
| `n4s3-unchecked` | 96090 | 11 | 11 s |
| `leave-any-shard-unchecked` (broken) | 1019 | 19, back to 12 | 1 s |

A broken variant's depth is the states of its counterexample. The loop's, and the distinct states of `assign-whatever-is-heard`, vary from run to run. The `-unchecked` worlds and their broken variant ran on 8 workers and a 4 GB heap, with `-lncheck final`; `n3s2` and `n4s3` have the very states of their worlds that look (no node is ever assigned there), `n4s2` 212 more.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/storage/worlds/n4s2 -lncheck final
docker exec -w $PWD oldnet spec/run.sh 2-decisions/storage/broken/tell-none
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`. `-lncheck final` checks liveness once, at the end, and not every minute as well.
