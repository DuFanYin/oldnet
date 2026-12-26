# spec/2-decisions/filling/

`Filling.tla` checks how a shard with no node comes to have one, with nobody to assign it: each node decides for itself, by its own roster.

## The model

A node is on one shard at any time. There is no time and no messages; there is no request (that is `../keep/`'s) and there are no weights (`../storage/`'s).

- `ros[m][n]` is the shard `m`'s roster has `n` on. At the start, and when `m` starts again, it is the layout's, whatever `n` is on.
- `absent[m]` is whom `m` takes as absent.
- `word[m][n]` is the shard `n`, a node of a lower id, last told `m` itself that it is on. That word may be old.

What `m` makes of them:

| what | rule |
|---|---|
| an empty shard (`EmptyTo`) | none of the nodes the roster has there is taken as up |
| a spare node (`SpareTo`) | one of a lower id is up on the same shard. The one of the lowest id never is |
| who goes where (`GoesTo`) | all the pairs of a spare node and an empty shard stand in one order, the same for every node, and are taken from the first down, each node and each shard once |
| when it goes (`Go`) | at once when it finds itself in a pair so taken, if a node of a lower id that is up on its shard, by its roster, last told it itself that it is on this shard, however long ago (`MayGo`). It waits for nothing else, and no rule makes a word void |

`m` hears `n` itself (`Hear`), or hears of it from others (`HearOf`): the second brings where `n` is and that it is up, and no word of `n`'s own. Taken for granted: every node is heard by every other in the end (`Listed`, `../../4-exchange/roster/`), and one that stopped is taken as absent in the end (`Absent`, `../../5-evidence/hearsay/`). A node that is up is taken as absent by mistake at most `MIS` times, and while it is cut off.

## Properties

| property | kind | what it says |
|---|---|---|
| `Filled` | liveness | if as many nodes as there are shards stay up from some time on, every shard has a node from some time on |
| `MovesEnd` | liveness | there are finitely many moves, in any world |
| `NoneEmptied` | action | in a world with no stop, no move leaves a shard without a node, whatever the rosters say: `m` goes on the word of `y`, `y` left, if it did, on the word of one of a lower id still, and so on down to one that is there |

`NoneEmptied` with a stop has an exception, which `../keep/` states and checks.

## Results

TLC with 8 workers on 4 cores.

| world | what it is | checks | distinct states | time |
|---|---|---|---|---|
| `worlds/n3s2-stop` | three nodes, two shards, the nodes on any shards at first and each roster the layout's; one stops, so that as many nodes as shards are left | `Filled`, `MovesEnd` | 2,755 | 1 s |
| `worlds/n4s2-stops` | the same with four nodes, of which two stop | `Filled`, `MovesEnd` | 942,336 | 1 min 37 s |
| `worlds/n4s3-stops` | four nodes, three shards; two stops and a restart | `Filled`, `MovesEnd` | 41,776 | 3 s |
| `worlds/n3s2-faults` | as `n3s2-stop`, with two stops, two restarts, a node taken as absent by mistake, and one cut off for a while | `Filled`, `MovesEnd` | 3,374,081 | 3 min 46 s |
| `worlds/n5s3-stops` | five nodes, three shards; two stop, so that two nodes may be spare and two shards empty | `Filled`, `MovesEnd` | 180,608 | 20 s |
| `worlds/n3s2-quiet` | three nodes, two shards, the nodes on any shards at first; no stop, one taken as absent by mistake | `NoneEmptied` | 5,648 | 1 s |
| `worlds/n3s2-cut` | the same; one is cut off from the rest for a while, and none taken as absent by mistake | `NoneEmptied` | 61,580 | 2 s |
| `worlds/n4s3-quiet` | four nodes, three shards, the nodes on any shards at first; no stop, one taken as absent by mistake | `NoneEmptied` | 48,238,343 | 1 h 25 min (2 workers) |

Each broken variant, in `broken/FillingBroken.tla`, swapped in by a configuration of `broken/`, fails the property named:

| configuration | swapped in | result |
|---|---|---|
| `leaves-by-the-layout` | `MayGo <- MayGoByRoster`: a node leaves by what its roster has of the one of the lower id, which said nothing to it | `NoneEmptied` violated in the first move: the roster has it there because the layout does, and it is elsewhere |
| `further-stays` | `Lower <- Further`, `Before <- Another`: the node further in the request stays, not the one of the lower id | `NoneEmptied` violated, 8 states: each hears the other further, for which is further changes, and both go |
| `counts-the-stopped` | `There <- ThereByRoster`: a shard is empty when the roster has no node there, up or not | `Filled` violated: the shard of the node that stopped is never empty to anyone |

## What spares moves alone

That the pairs stand in one order breaks nothing here when it is left out: it makes moves fewer. With `GoesTo <- GoesAnywhere`, a spare node going to any empty shard, nothing is violated in `n3s2-stop` (3,055 distinct states), `n4s2-stops` (1,709,214) and `n4s3-stops` (41,776): several nodes go to one shard then, and all but one go on from there.

That a word may be old needs no rule either. However old it is, with no stop the shard it was said of has a node; with one, the shard is filled again.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/filling/worlds/n3s2-stop
```
