# spec/2-decisions/filling/

`Filling.tla` checks how a shard with no node comes to have one, with nobody to assign it: each node decides for itself, by its own roster.

## The model

A node is on one shard at any time. There is no time and no messages; there is no request (that is `../keep/`'s) and there are no weights (`../storage/`'s).

- `ros[m][n]` is the shard `m`'s roster has `n` on. At the start, and when `m` starts again, it is the layout's, whatever `n` is on.
- `absent[m]` is whom `m` takes as absent.
- `paired[m]` is whether `m` finds itself in a pair (below). It follows from the rest, and is kept to see a pair begin and end.
- `word[m][n]` is the shard `n`, a node of a lower id, last told `m` itself that it is on, since `m` found itself in a pair. When it is in a pair no more, or moves, its words are gone, and with the next pair they begin anew.
- `cut` is the pairs of nodes that no datagram passes between: a node and all the others, or two nodes that others both hear.

What `m` makes of them:

| what | rule |
|---|---|
| an empty shard (`EmptyTo`) | none of the nodes the roster has there is taken as up |
| a spare node (`SpareTo`) | one of a lower id is up on the same shard. The one of the lowest id never is |
| who goes where (`GoesTo`) | all the pairs of a spare node and an empty shard stand in one order, the same for every node, and are taken from the first down, each node and each shard once |
| when it goes (`Go`) | when it finds itself in a pair so taken and a node of a lower id that is up on its shard, by its roster, tells it itself that it is on this shard (`MayGo`). A word from before the pair does not count (`Counts`, `Keeps`): so it asks, and an answer is all it waits for |

`m` hears `n` itself (`Hear`), or hears of it from others (`HearOf`): the second brings where `n` is and that it is up, and no word of `n`'s own; it needs no path between the two, only a third node that hears both. Taken for granted: every node is heard by every other in the end (`Listed`, `../../4-exchange/roster/`), and one that stopped is taken as absent in the end (`Absent`, `../../5-evidence/hearsay/`). A node that is up is taken as absent by mistake at most `MIS` times, and while nothing of it comes. A cut heals: between two nodes that are up, what is said again and again gets through in the end.

## Properties

| property | kind | what it says |
|---|---|---|
| `Filled` | liveness | if as many nodes as there are shards stay up from some time on, every shard has a node from some time on |
| `MovesEnd` | liveness | there are finitely many moves, in any world |
| `GivesWay` | liveness | two nodes do not stay on one shard for good while another has none, whether there are nodes for all the shards or not |
| `NoneEmptied` | action | in a world with no stop, no move leaves a shard without a node, whatever the rosters say: `m` goes on the word of `y`, `y` left, if it did, on the word of one of a lower id still, and so on down to one that is there |
| `NotOnTheGone` | action | in any world, a move leaves a shard without a node only if a node of that shard stopped after the one that goes, or one that left the shard before it, found itself in a pair. So a node does not go on the word of one that was gone by then |

`NoneEmptied` with a stop has an exception, which `../keep/` states and checks; `NotOnTheGone` says how narrow it is. Two ghosts carry it, kept with `GHOST` alone: `hole[m]`, a node of `m`'s shard stopped since `m` found itself in a pair; `late`, the shards left by a node with such a hole.

## Results

TLC with 4 workers on 2 cores.

| world | what it is | checks | distinct states | time |
|---|---|---|---|---|
| `worlds/n3s2-stop` | three nodes, two shards, the nodes on any shards at first and each roster the layout's; one stops, so that as many nodes as shards are left | `Filled`, `MovesEnd` | 1,165 | 1 s |
| `worlds/n4s2-stops` | the same with four nodes, of which two stop | `Filled`, `MovesEnd` | 120,206 | 1 min 12 s |
| `worlds/n4s3-stops` | four nodes, three shards; two stops and a restart | `Filled`, `MovesEnd` | 3,698 | 4 s |
| `worlds/n3s2-faults` | as `n3s2-stop`, with two stops, two restarts, a node taken as absent by mistake, and one cut off for a while | `Filled`, `MovesEnd` | 686,084 | 4 min 29 s |
| `worlds/n5s3-stops` | five nodes, three shards; two stop, so that two nodes may be spare and two shards empty | `Filled`, `MovesEnd` | 4,117 | 9 s |
| `worlds/n4s3-path` | four nodes, three shards; one stop, one restart, and the path between two nodes cut for a while, others hearing both | `Filled`, `MovesEnd`, `GivesWay` | 2,160 | 2 s |
| `worlds/n3s2-quiet` | three nodes, two shards, the nodes on any shards at first; no stop, one taken as absent by mistake | `NoneEmptied` | 1,908 | 2 s |
| `worlds/n3s2-cut` | the same; one is cut off from the rest for a while, and none taken as absent by mistake | `NoneEmptied` | 20,820 | 3 s |
| `worlds/n4s3-quiet` | four nodes, three shards, the nodes on any shards at first; no stop, one taken as absent by mistake | `NoneEmptied` | not whole: 953,562 with no violation | stopped after 10 min |
| `worlds/n3s2-gone` | three nodes, two shards, the nodes on any shards at first; two stops, a restart, one taken as absent by mistake, one cut off for a while | `NotOnTheGone` | 582,790 | 50 s |
| `worlds/n4s2-gone` | four nodes, two shards, the nodes on any shards at first; two stops | `NotOnTheGone` | 135,947 | 20 s |
| `worlds/n5s3-gone` | five nodes, three shards; two stops, which leave as many nodes as shards | `NotOnTheGone` | 4,229 | 5 s |

`n4s3-quiet` was checked whole with the swaps of `any-old-word` (below), under which a node may do all it may here, and more: 48,238,343 distinct states, 1 h 25 min with 2 workers, no violation. What no move does there none does here.

Each broken variant, in `broken/FillingBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `leaves-by-the-layout` | `MayGo <- MayGoByRoster`: a node leaves by what its roster has of the one of the lower id, which said nothing to it | `NoneEmptied` violated in the first move: the roster has it there because the layout does, and it is elsewhere |
| `further-stays` | `Lower <- Further`, `Before <- Another`: the node further in the request stays, not the one of the lower id | `NoneEmptied` violated, 8 states: each hears the other further, for which is further changes, and both go |
| `any-old-word` | `Counts <- CountsAlways`, `Keeps <- KeepsWhileUp`: a node leaves on the last word of the one of the lower id, however old | `NotOnTheGone` violated, 6 states: node 0 tells node 2 that it is on their shard, and stops together with node 1, the only one of the other; node 2 takes node 1 as absent first, and goes to its shard on node 0's word: their own has no node now |
| `word-of-an-earlier-pair` | `Keeps <- KeepsWhileUp` alone: a word heard in a pair counts in the next one too | `NotOnTheGone` violated, 6 states: node 1 has node 0's word while it takes the other shard as empty, by an old roster; it hears that shard's node, and is in no pair; node 0 stops; node 1 takes the other shard's node as absent by mistake, and goes on the word it still has |
| `counts-the-stopped` | `There <- ThereByRoster`: a shard is empty when the roster has no node there, up or not | `Filled` violated: the shard of the node that stopped is never empty to anyone |
| `path-stays-cut` | nothing: `n4s3-path` with no restart, and the cut never heals. Not a rule but the premise broken | `Filled` violated: the two are on one shard, others hear both, so nobody takes either as absent and the pair is the same to all; the one that is to go never has the other's word |

## What spares moves alone

That the pairs stand in one order breaks nothing here when it is left out: it makes moves fewer. With `GoesTo <- GoesAnywhere`, a spare node going to any empty shard, nothing is violated in `n3s2-stop` (1,354 distinct states), `n4s2-stops` (213,585) and `n4s3-stops` (3,698): several nodes go to one shard then, and all but one go on from there.

## Why a word must come after the pair

With no stop the age of a word does not matter: however old it is, the shard it was said of has a node (`NoneEmptied` holds with `any-old-word` too). With one it does. Nodes that stop together are not taken as absent together: how long ago a node was last known to be alive differs from one to the next, and for a while the shard to be filled is empty to `m` and the node of its own shard, gone as well, is not absent yet. That is so each time many stop at once. A word from before lets `m` go then, and a second shard is empty, to be filled by a node that may have to pull its weights. One that is gone gives no answer: `m` stays, takes it as absent in the end, and is spare no more, or goes on the word of another.

What is left is a node that answers and stops then, before the other has gone. The shard is filled again like any other.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/filling/worlds/n3s2-stop
```
