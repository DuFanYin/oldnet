# spec/4-exchange/taking/

`Taking.tla` checks how a node takes a value of another, by datagrams. `../../2-decisions/integrated` has no datagrams: there a step is enabled once an up node holds its input, and the coordinator judges a value lost by what the believed nodes hold. This module checks what that takes for granted, for one value and one node that lacks it (the asker).

## The model

- The nodes that may hold the value: each runs or has stopped, and holds the value or not. `HOME` are those the layout names for the value, the asker's candidates from the start: the nodes of the shard that makes it and of the shards that use it (a node comes to hold a value by making it, or by taking it for its own step).
- The coordinator's record of a node is what the node said last: whether it holds the value. No datagram is modelled between them: a node says the truth as it is, and the coordinator keeps the latest (a datagram's stamp orders them), so its record is the node's state at some time before. It takes a node that stopped as absent, and may take one that is up as absent by mistake. It tells the asker which nodes off the layout hold the value, as it believes: a node moved to another shard keeps what it made.
- Between the asker and a node, the asks and the answers are datagrams. A path may be cut, both ways (the asker takes a node as answering by the echo of its own datagrams); on a path that is not cut, a bounded number are lost.
- The value is of `PIECES` pieces. An answer says whether the node holds the value and carries a piece of it if so; whoever gives a piece, it is the value's. A node answers by what it holds, not by what its record says: a record may say less (what a node took of another is not in it).

The asker's rule is the protocol's core, with no optimization. The search in turn is `Search.tla`'s (`common/`), which `Turns` and `Awaiting` take too; how many turns a candidate was passed over is counted from the asker's last ask of it, whatever answers come meanwhile (`../turns` says why):

| action | what it does |
|---|---|
| `Ask(x)` | of the candidates, a node that answers and said it holds the value is asked, and the one asked last as long as it is such a one; with none, the next candidate in turn, one that does not answer passed over at most `SKIPS` turns running |
| `Unanswered(x)` | an answer's time goes by with none: `x` is taken as not answering (it may yet answer) |
| `AskArrives(x)`, `AnswerArrives(x)` | the ask comes to `x`, which answers; its answer comes to the asker |
| `Says(x)`, `TakenAbsent(x)`, `Tell` | the coordinator hears `x`; takes one that stopped as absent; tells the asker who holds the value off the layout |

The world's acts: `Stop(x)` (at most `F`), `Cut(x)` (at most `CUTS`) and `Heal(x)`, `Turn(x)` (a node comes to hold the value or lets it go, at most `TURNS`), `AskLost`, `AnswerLost` (at most `LOSSES`), `Misjudged(x)` (at most `MIS`). The protocol's acts, a datagram's arrival and `Heal` are weakly fair: **a cut heals**. That is the one place that says datagrams between two nodes that are up get through in the end, and the protocol is not said to finish in a world where a path between two of them stays cut (`broken/cut-for-good` shows what fails there). The model stops once the asker has the value.

## Properties

| property | what it says |
|---|---|
| `Taken` | a value that an up node within reach goes on holding is taken (`Integrated`: an up node holds a step's input, so the step is enabled) |
| `Known` | while the coordinator believes the value held, the asker comes to have it, or the coordinator comes to believe it held no more: no value is counted as held and out of the asker's reach for good, which would leave its shard waiting and never recomputed |

## Results

TLC with 16 workers; every world checks `TypeOK`, `Taken` and `Known`, and none is violated. The worlds with three nodes have two of them on the layout, a value of two pieces and `SKIPS = 1`; each bounds the faults of one kind, since all of them at once do not finish (stopped at 24 million distinct states, nothing violated by then).

| world | the faults | distinct states | time |
|---|---|---|---|
| `worlds/n2` | two nodes, one on the layout: a stop, a cut, a loss, a turn and a misjudgment, one each | 1,539,304 | 1 min 40 s |
| `worlds/n3-stops` | a stop and a turn | 5,209,877 | 8 min 51 s |
| `worlds/n3-cuts` | a cut and a loss | 942,103 | 1 min 34 s |
| `worlds/n3-misjudged` | a misjudgment and a turn | 11,208,645 | 17 min 45 s |

Each broken variant, in `broken/TakingBroken.tla` (which extends `Taking`), swapped in by a configuration in `broken/` named for it, fails the property its configuration names. The variants take one constant more, `MAKERS`: those of `HOME` on the shard that makes the value (the others are on a shard that uses it).

| configuration | swapped in | result |
|---|---|---|
| `told-of-none` | `Tell <- TellNone`: the coordinator tells the asker of no node off the layout | `Taken` violated: the one node that holds the value is off the layout and is never asked |
| `cut-for-good` | `Heal <- HealNever`: a cut path stays cut | `Known` violated: the coordinator hears the node that holds the value and goes on counting it, and the asker cannot reach it. (`Taken` holds there all the same: what is within reach is taken) |
| `stays-with-the-silent` | `Givers <- GiversThoughQuiet`: the asker stays with the node that said it holds the value, whether it answers or not | `Taken` violated: that node gives a piece and stops, and the asker never asks the other node that holds the value |
| `says-more-than-held` | `Answer <- AnswerClaims`: a node says it holds the value when it does not, and gives nothing | `Taken` violated: the asker stays with a node that claims the value and never gets the rest |
| `candidates-of-makers` | `Candidates <- CandidatesOfMakers`: of the layout's nodes the asker asks only those of the shard that makes the value | `Taken` violated: the one node that holds the value is of a shard that uses it, and is never asked |
| `answers-by-record` | `Answer <- AnswerByRecord`: a node answers by its record, which tells what it made, not what it took of another | `Taken` violated: the node that holds the value took it, says it lacks it, and gives nothing |
| `passed-over-for-good` | `TurnNext <- TurnNextForGood`, `TurnCounted <- TurnCountedNot`: a candidate that does not answer is passed over with no bound | `Taken` and `Known` violated: one datagram lost, and the node that holds the value is never asked again |
| `absent-never` | `TakenAbsent <- TakenAbsentNever`: the coordinator never takes a node that stopped as absent | `Known` violated: it goes on counting what the stopped node held |

One of the asker's choices is no rule of these properties: among the nodes that said they hold the value, the one asked last first. With any of them in its place `Taken` and `Known` hold. It is there for what it spares (a value comes of one node, not of several at once), which no property here counts.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/taking/worlds/n3-cuts
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`.
