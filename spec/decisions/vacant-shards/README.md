# spec/decisions/vacant-shards/

`VacantShards.tla` checks how a shard with no node comes to have one, with nobody to assign it: each node decides for itself, by its own roster.

## The model

A node is on one shard at any time. There is no time and no messages; there is no request (that is `../log-replay/`'s) and there are no weights (`../shard-storage/`'s).

- `roster[m][n]` is the shard `m`'s roster has `n` on. At the start, and when `m` restarts, it is the layout's, whatever `n` is on.
- `declared_failed[m]` is whom `m` takes as failed.
- `is_matched[m]` is whether `m` finds itself in a pair (below). It follows from the rest, and is kept to see a pair begin and end.
- `confirmed_shard[m][n]` is the shard `n`, a node of a lower id, last told `m` itself that it is on, since `m` found itself in a pair. When it is in a pair no more, or moves, its words are gone, and with the next pair they begin anew.
- `cut_paths` is the pairs of nodes that no datagram passes between: a node and all the others, or two nodes that others both hear.

What `m` makes of them:

| what | rule |
|---|---|
| a vacant shard (`VacantTo`) | every node the roster has there is taken as failed |
| a spare node (`SpareTo`) | one of a lower id is running on the same shard. The one of the lowest id never is |
| who goes where (`MovesTo`) | all the pairs of a spare node and a vacant shard stand in one order, the same for every node, and are taken from the first down, each node and each shard once |
| when it goes (`Move`) | when it finds itself in a pair so taken and a node of a lower id that is running on its shard, by its roster, tells it itself that it is on this shard (`MayMove`). A word from before the pair does not count (`ConfirmationCounts`, `KeepsConfirmations`): so it asks, and an answer is all it waits for |

`m` hears `n` itself (`HearDirectly`), or hears of it from others (`HearOf`): the second brings where `n` is and that it is running, and no word of `n`'s own; it needs no path between the two, only a third node that hears both. Taken for granted: every node is heard by every other in the end (`Listed`, `../../exchange/roster/`), and one that was killed is taken as failed in the end (`IsFailed`, `../../evidence/node-liveness/`). A node that is running is taken as failed by mistake at most `MaxMisjudgements` times, and while nothing of it comes. A cut heals: between two nodes that are running, what is said again and again gets through in the end.

The program looks for its pair once a gossip interval, not at every datagram: finding it takes a pass over all the nodes. So a pair that ends and begins again for the same shard between two looks is one pair to it, and a word heard in the first part still counts. The model sees every end and is the stricter of the two. What the program adds is a word older by one interval at most; a shard left on it is left as on the word of a node that is killed just after it spoke, which the model allows.

## Properties

| property | kind | what it says |
|---|---|---|
| `Filled` | liveness | if as many nodes as there are shards stay running from some time on, every shard has a node from some time on |
| `MovesEnd` | liveness | there are finitely many moves, in any world |
| `SpareNodeMovesInTheEnd` | liveness | two nodes do not stay on one shard for good while another has none, whether there are nodes for all the shards or not |
| `NoMoveVacatesShard` | action | in a world with no kill, no move leaves a shard without a node, whatever the rosters say: `m` goes on the word of `y`, `y` left, if it did, on the word of one of a lower id still, and so on down to one that is there |
| `NoMoveOnWordBeforeKill` | action | in any world, a move leaves a shard without a node only if a node of that shard was killed after the one that goes, or one that left the shard before it, found itself in a pair. So a node does not go on the word of one that was gone by then |

`NoMoveVacatesShard` with a kill has an exception, which `../log-replay/` states and checks; `NoMoveOnWordBeforeKill` says how narrow it is. Two ghosts carry it, kept with `KeepsGhosts` alone: `shard_peer_killed[m]`, a node of `m`'s shard was killed since `m` found itself in a pair; `left_after_kill`, the shards that such a node left, and that had a node ever since.

## Results

TLC with 4 workers on 2 cores.

| world | what it is | checks | distinct states | time |
|---|---|---|---|---|
| `worlds/3-nodes-2-shards-1-kill` | three nodes, two shards, the nodes on any shards at first and each roster the layout's; one is killed, so that as many nodes as shards are left | `Filled`, `MovesEnd` | 1,165 | 1 s |
| `worlds/4-nodes-2-shards-2-kills` | the same with four nodes, of which two are killed | `Filled`, `MovesEnd` | 120,206 | 1 min 12 s |
| `worlds/4-nodes-3-shards-2-kills` | four nodes, three shards; two kills and a restart | `Filled`, `MovesEnd` | 3,698 | 4 s |
| `worlds/3-nodes-2-shards-2-kills-2-restarts-1-cut` | as `3-nodes-2-shards-1-kill`, with two kills, two restarts, a node taken as failed by mistake, and one cut off for a while | `Filled`, `MovesEnd` | 686,084 | 4 min 29 s |
| `worlds/5-nodes-3-shards-2-kills` | five nodes, three shards; two are killed, so that two nodes may be spare and two shards vacant | `Filled`, `MovesEnd` | 4,117 | 9 s |
| `worlds/4-nodes-3-shards-1-kill-1-path-cut` | four nodes, three shards; one kill, one restart, and the path between two nodes cut for a while, others hearing both | `Filled`, `MovesEnd`, `SpareNodeMovesInTheEnd` | 2,160 | 2 s |
| `worlds/3-nodes-2-shards-1-misjudged` | three nodes, two shards, the nodes on any shards at first; no kill, one taken as failed by mistake | `NoMoveVacatesShard` | 1,908 | 2 s |
| `worlds/3-nodes-2-shards-1-cut` | the same; one is cut off from the rest for a while, and none taken as failed by mistake | `NoMoveVacatesShard` | 20,820 | 3 s |
| `worlds/4-nodes-3-shards-1-misjudged` | four nodes, three shards, the nodes on any shards at first; no kill, one taken as failed by mistake | `NoMoveVacatesShard` | not whole: 332,964 on two CPUs (901,446 after nine minutes on four), with no violation | stopped after 10 min |
| `worlds/3-nodes-2-shards-2-kills-with-ghosts` | three nodes, two shards, the nodes on any shards at first; two kills, a restart, one taken as failed by mistake, one cut off for a while | `NoMoveOnWordBeforeKill` | 582,790 | 50 s |
| `worlds/4-nodes-2-shards-2-kills-with-ghosts` | four nodes, two shards, the nodes on any shards at first; two kills | `NoMoveOnWordBeforeKill` | 135,947 | 20 s |
| `worlds/5-nodes-3-shards-2-kills-with-ghosts` | five nodes, three shards; two kills, which leave as many nodes as shards | `NoMoveOnWordBeforeKill` | 4,229 | 5 s |

`4-nodes-3-shards-1-misjudged` was checked whole with the swaps of `any-old-word` (below), under which a node may do all it may here, and more: 48,238,343 distinct states, 1 h 25 min with 2 workers, no violation. What no move does there none does here.

Each broken variant, in `broken/VacantShardsBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `moves-by-roster-alone` | `MayMove <- MayMoveByRoster`: a node leaves by what its roster has of the one of the lower id, which said nothing to it | `NoMoveVacatesShard` violated in the first move: the roster has it there because the layout does, and it is elsewhere |
| `node-with-more-progress-stays` | `HasLowerId <- HasMoreProgress`, `HasLowerIdByRoster <- IsAnotherNode`: the node further in the request stays, not the one of the lower id | `NoMoveVacatesShard` violated, 8 states: each hears the other further, for which is further changes, and both go |
| `any-old-word` | `ConfirmationCounts <- ConfirmationAlwaysCounts`, `KeepsConfirmations <- KeepsConfirmationsWhileRunning`: a node leaves on the last word of the one of the lower id, however old | `NoMoveOnWordBeforeKill` violated, 6 states: node 0 tells node 2 that it is on their shard, and is killed together with node 1, the only one of the other; node 2 takes node 1 as failed first, and goes to its shard on node 0's word: their own has no node now |
| `word-of-an-earlier-match` | `KeepsConfirmations <- KeepsConfirmationsWhileRunning` alone: a word heard in a pair counts in the next one too | `NoMoveOnWordBeforeKill` violated, 6 states: node 1 has node 0's word while it takes the other shard as vacant, by an old roster; it hears that shard's node, and is in no pair; node 0 is killed; node 1 takes the other shard's node as failed by mistake, and goes on the word it still has |
| `counts-failed-nodes` | `CountsForItsShard <- AlwaysCountsForItsShard`: a shard is vacant when the roster has no node there, running or not | `Filled` violated: the shard of the node that was killed is never vacant to anyone |
| `premises/path-stays-cut` | nothing: `4-nodes-3-shards-1-kill-1-path-cut` with no restart, and the cut never heals. Not a rule but the premise broken | `Filled` violated: the two are on one shard, others hear both, so nobody takes either as failed and the pair is the same to all; the one that is to go never has the other's word |

## What spares moves alone

That the pairs stand in one order breaks nothing here when it is left out: it makes moves fewer. With `MovesTo <- MovesToAnyVacant`, a spare node going to any vacant shard, nothing is violated in `3-nodes-2-shards-1-kill` (1,354 distinct states), `4-nodes-2-shards-2-kills` (213,585) and `4-nodes-3-shards-2-kills` (3,698): several nodes go to one shard then, and all but one go on from there.

## Why a word must come after the pair

With no kill the age of a word does not matter: however old it is, the shard it was said of has a node (`NoMoveVacatesShard` holds with `any-old-word` too). With one it does. Nodes killed together are not taken as failed together: how long ago a node was last known to be alive differs from one to the next, and for a while the shard to be filled is vacant to `m` and the node of its own shard, gone as well, is not taken as failed yet. That is so each time many are killed at once. A word from before lets `m` go then, and a second shard is vacant, to be filled by a node that may have to pull its weights. One that is gone gives no answer: `m` stays, takes it as failed in the end, and is spare no more, or goes on the word of another.

What is left is a node that answers and is killed then, before the other has gone. The shard is filled again like any other.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh decisions/vacant-shards/worlds/3-nodes-2-shards-1-kill
```
