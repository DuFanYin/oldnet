# spec/2-decisions/queue/

`Queue.tla` checks how a request comes in, waits its turn and ends, with no node in a place of its own. A requester has one request at a time and numbers it itself; the number is the request's name and its place. Each node keeps of every requester the greatest number it heard of, whether it has that request itself, and the tokens made of it; it computes the first of what it has, but for what another node says it holds every token of. The requester counts for itself how many nodes wrote its number.

## The model

There is no time and no messages, only the order of events. To hear is an act (`Hear`): node `n` joins into its head one thing another node says, up and on the same side of a cut. Of a request it may hear the name alone, the request itself coming later (`APART`). The tokens of a request it has a node asks for by name, of a node that has more (`TakeTokens`; how, is `../../4-exchange/taking/`). A token is made by `S` nodes at once (one a shard of one stage), up, on one side, each computing the request (`Make`). With `S = 1` a node computes, at each step, what it is to compute then; with `S > 1` each holds a run of its own (the KV cache), and takes up another as a step of its own (`Switch`).

A node's head is in two places: `mem[n]`, what it put in its storage and acts on, and `disk[n]`, what is written, which is what it says, gives and is counted for. A stop loses what was put and not written. A number new to a node that came with the request itself may be written first and the request after it (`Write`, `NumberFirst`), and a stop may come between the two: the node starts again with the number alone, and says so.

A cell of a head is a requester's number `n`, the tokens `t` of the request, -1 if the request itself is not here, and a ghost, `of`: which of the requester's requests it is.

| rule | operator | what it says |
|---|---|---|
| the number a request takes | `Next1`, `Start` | one more than the greatest a node reported since the requester had this request, and than any it used |
| ending | `Says`, `End` | a number a requester says ends whatever it asked for under a smaller one. With no other request to ask for, it says its next number with no request behind it, for which it need hear nobody |
| two cells join | `Joined` | the greater number stands, with the request itself or without: a name heard ends what was before it |
| what is queued | `Queue` | the request itself is here, and its last token not made |
| what a node is to compute | `ToCompute`, `WholeElsewhere` | what is queued, but for those a node that is up and heard says it holds every token of |
| which of them | `LaneOf`, `FirstOf` | the least number, of the same number the least requester; whether the requester talks is not asked. With none to compute, it keeps the run it holds |
| switching drops the run alone | `Displace` | nothing of the head of the request left goes |
| what a node tells of | `InTurn` | every request it has, each in its turn, computed to its last token or not. A number with no request behind it is not in the turn |
| ... and answers | `Answers` | to a node that tells of a request: that the requester is at a greater number |
| what number it reports | `Report`, `Reports` | the greatest of its cells and of what others reported to it since it started (in memory alone); to a requester, once it heard one other node |
| accepted, or known to have ended | `HearWrote`, `Enough` | the requester was told by `MIN` nodes that they wrote its number, with the request itself if there is one |
| whom it tells | `Talks` | one node after another: it turns from one that told it so, and passes over one that does not answer. An empty number goes round among the nodes only to those that have a request of its, so that `MIN` nodes write it is the requester's own doing |

`Network` is what the network does by itself: every act but the requester's (`Start`, `End`, `Quiet`, `Resay`, `Take`) and the faults. Fairness is one: `WF_vars(Network)`. **Nothing of the requester's is fair**: it may fall silent at any time. The network's acts are finitely many in any behavior, so it comes to do nothing more (`AtRest`), and `Live` and `Drains` hold if and only if what they ask for holds in every state at rest, which is an invariant and is checked far faster.

Not modelled: shards, stages and where each node is; the logs, replay and the KV cache's content (`Keep`); that what was changed last is told first, which only makes it faster; that a node's word on its way is late; a requester whose own numbers go back; a stream of requests without end (`KeepsPlace` is what such a stream leans on).

## Properties

| property | kind | what it says |
|---|---|---|
| `Live`, `LiveAtRest` | liveness, and its invariant at rest | an accepted request is computed to its last token, written in the storage of a node that is up, or its requester ends it: whether the requester speaks or not |
| `HeardAtRest` | invariant | a requester that goes on talking is told, while there are `MIN` nodes up; and its request is computed, while there are `S` |
| `Drains`, `DrainsAtRest` | liveness, invariant | no lane is taken for ever |
| `KeepsPlace` | invariant | once a number came to every node, any number a requester takes on hearing a node report is greater: before a request that came to all there is what was there, and of each requester at the most the one request it had taken a number for by then. The premise, where storages are emptied: the first word a node hears after it is not of another that was emptied and heard none since |
| `NoNeedlessSwitch` | action | a node is taken off a request it is still to compute only for another it is to compute |
| `LetGoAtRest` | invariant | at rest no node has a request that some node knows to have ended. That it ended need not come to a node that has nothing of it |
| `ToldGrows` | action | what a node has written only grows (unless its storage is emptied) |
| `EndedStays` | action | a requester's number never goes back in a node's storage (unless it is emptied) |
| `NoneRevived` | invariant | a node has no request that it wrote had ended |
| `IdealSafe`, `IdealLive` | refinement | of each request, `../../1-observed/ideal/Ideal.tla`: its requester gets its tokens one after another and no other request's; and every one of them, if it goes on wanting it, says so until it is told, and takes the tokens there are |

## Worlds

"At rest" is the invariants with `ToldGrows`, `EndedStays`, `NoNeedlessSwitch` and `IdealSafe`; "all" is those, `Live`, `Drains` and `IdealLive`. TLC, breadth first, on 2 threads of a busy machine.

| world | what it is | checks | distinct states | depth | time |
|---|---|---|---:|---:|---:|
| `n3r2` | 3 nodes, 2 requesters that come at about the same time, each telling its number to a node of its own first; no fault; a name comes with its request itself | at rest | 1,621,521 | 26 | 10 min 29 s |
| `n2r2-wipe` | 2 nodes, 2 requesters, each telling its number to a node of its own first; one storage emptied, so that its node knows no number and none of the requests | at rest | 1,092,809 | 27 | 3 min 4 s |
| `n2r2-stop` | the same; one node stops for good: the other may have left to it a request it computed | at rest | 1,179,163 | 31 | 3 min 24 s |
| `n2r2-restart` | the same; a node stops and starts again | at rest | 3,681,780 | 32 | 9 min 33 s |
| `n2r2-cut` | the same; the nodes are parted, a request come in on each side, and joined again | at rest | 300,765 | 25 | 56 s |
| `n3r1-stop` | 3 nodes, 1 requester, telling its number to any node; one node stops for good, it may be one of those that said they wrote it | at rest | 159,366 | 21 | 33 s |
| `n3r1-cut` | 3 nodes, 1 requester with a request of two tokens, telling its number to any node, on either side of a cut | all | 121,335 | 19 | 2 min 16 s |
| `n3r1-wipes2-m3` | 3 nodes, 1 requester, telling its number to any node; accepted once 3 nodes wrote it; two storages emptied | at rest but `KeepsPlace` | 161,517 | 21 | 41 s |
| `n3r1-wipes2-m2` | the same, accepted once 2 nodes wrote it | at rest but `LiveAtRest`, `KeepsPlace` | 121,398 | 19 | 32 s |
| `n2r2s2-cut` | 2 nodes, 2 requesters, telling their numbers to either; a token takes both nodes; parted once | all | 344,190 | 29 | 8 min 11 s |
| `n2r2s2-restart` | 2 nodes, 2 requesters, each telling its number to a node of its own first; a token takes both nodes; one of them stops and starts again | at rest | 6,228,066 | 41 | 11 min 44 s |
| `n2r1q2-restarts` | 2 nodes, 1 requester with two requests one after the other, telling its numbers to either node; both nodes stop and start again | at rest | 185,607 | 29 | 19 s |
| `n2r1t2-restarts` | the same with one request of two tokens | all | 30,573 | 23 | 19 s |
| `n2r1-wipe` | 2 nodes, 1 requester telling its number to either; one storage emptied | all | 3,024 | 15 | 4 s |
| `n2r1t2-wipe` | the same with two tokens: the node emptied may have fewer of them than the requester took | all | 6,302 | 19 | 6 s |
| `n2r1q2-wipe-restart` | 2 nodes, 1 requester with two requests, telling its numbers to either node; one storage emptied, and one stop and start | at rest | 942,794 | 32 | 1 min 23 s |
| `n2r2s2-m1` | 2 nodes, 2 requesters, each telling its number to a node of its own first; a token takes both nodes, and a request is accepted once one node wrote it: the other comes to have it of that one | at rest | 13,456 | 26 | 4 s |
| `n2r2q2` | 2 nodes, 2 requesters with two requests each, each telling its numbers to a node of its own first: one may take a number and tell it long after; no requester takes its tokens, and it ends a request by its next | at rest | 489,272 | 23 | 1 min 55 s |

`n3r2` takes a name with its request itself (`APART = FALSE`): with a name apart from its request it was not checked whole in 20 minutes (2,856,589 distinct states, none against a property). A name heard apart from its request is the worlds' of two nodes.

Three nodes and two requesters with a fault were not checked whole even so, and with numbers up to 3 (each requester takes one and ends it), each stopped at 30 minutes, none against a property: `n3r2-wipe`, one storage emptied, 3,938,872 distinct states; `n3r2-stop`, node 2, which no requester tells its number to, stopping for good, 6,327,340. Where what each brings is checked whole:

| not checked whole | what it brings | checked whole in |
|---|---|---|
| `n3r2-wipe` | a node emptied, with two requesters: it knows no number and none of the requests, and reports once it heard another | `n2r2-wipe` (two requesters), `n3r1-wipes2-m3`, `n3r1-wipes2-m2` (three nodes, two emptied); the broken variants `reports-unheard`, `reports-cells-alone` are caught on it |
| `n3r2-stop` | a node no requester tells its number to stops for good, having computed a request it heard of from the others | `n3r1-stop`: its requester tells any node, so in some behaviors never node 0, the one that stops, which computes the request it heard of from the others; with two requesters, `n2r2-stop` |
| three nodes, two requesters: a restart, a cut, a cut with a token of two nodes (not run whole) | | `n2r2-restart`, `n2r2s2-restart`, `n2r1q2-restarts`; `n2r2-cut`, `n3r1-cut`; `n2r2s2-cut` |

The broken variants on `n3r2` take a name apart from its request; `n3r2-wipe` in the table of broken variants is `n3r2` so, with one storage emptied.

`n3r1-wipes2-m2-hole` is `n3r1-wipes2-m2` asked for `LiveAtRest`, which is to fail (and does, in 12 states): the two nodes that told the requester are emptied before the third heard of the request. `MIN` nodes stand for `MIN - 1` storages emptied, not more. The request is lost only until its requester says it again (`HeardAtRest`, which holds there).

## Broken variants

In `broken/QueueBroken.tla`, swapped in by a configuration of `broken/` named for it.

| configuration | on | swapped in | fails |
|---|---|---|---|
| `greatest-replaces` | `n3r2` | `LaneOf <- LaneOfGreatest`: the greatest request a node has takes the lane | `LiveAtRest`, 16 states |
| `unanswered` | `n2r2s2-cut` | `LaneOf <- LaneOfGreatest`: the same, as its requester sees it | `IdealLive`, 20 states |
| `floor` | `n3r2` | `Heed <- HeedFloor`: a node takes every request before one it has computed as passed | `LiveAtRest`, 15 states |
| `finish-first` | `n2r2s2-cut` | `LaneOf <- LaneOfHolding`: the run a node holds is computed to its last token before it takes up another | `LiveAtRest`, 13 states |
| `queued-alone` | `n3r2` | `LaneOf <- LaneOfQueued`: a node computes the first of its queue, whoever says it holds every token of it | `NoNeedlessSwitch`, 8 states |
| `ties-unshared` | `n2r2s2-cut` | `LaneOf <- LaneOfTies`: of the same number, a node of an odd id takes the greater requester first | `LiveAtRest`, 13 states |
| `switch-drops-head` | `n2r2s2-cut` | `Displace <- DisplaceDrop`: a node that takes up another request lets go of the head of the one it computed | `LiveAtRest`, 16 states |
| `yield-to-silent` | `n3r2` | `LaneOf <- LaneOfTalking`: a request is computed only while its requester talks | `LiveAtRest`, 8 states |
| `name-alone` | `n3r2` | `Queue <- QueueOfNames`: a name is queued without the request itself | `DrainsAtRest`, 7 states |
| `join-overwrites` | `n3r2` | `Joined <- JoinedOverwrites`: a node that hears another takes what that one says in the place of its own | `ToldGrows`, 5 states |
| `head-in-memory` | `n2r1q2-restarts` | `Recover <- RecoverNone`: the head is in memory alone | `LiveAtRest`, 15 states |
| `ended-in-memory` | `n2r1q2-restarts` | `Recover <- RecoverEndedNot`: a number with no request behind it is in memory alone | `EndedStays`, 6 states |
| `forgets` | `n3r2` | `Heed <- HeedForgets`: a node keeps nothing of a requester whose request it has not | `NoneRevived`, 10 states |
| `ended-not-answered` | `n2r2s2-restart` | `Answers <- AnswersNot`: a node that knows a greater number does not say so to one that has a request of a smaller | `DrainsAtRest`, 19 states |
| `speaks-of-the-queue-alone` | `n3r2` | `InTurn <- InTurnQueued`: a node does not tell of a request it has computed to its last token | `LetGoAtRest`, 12 states |
| `tells-the-same` | `n2r2s2-m1` | `InTurn <- InTurnFirst`: a node tells of the first request it has, always the same one | `LiveAtRest`, 12 states |
| `accept-on-put` | `n2r1q2-restarts` | `Said <- SaidPut`: a node says and is counted for what it put, written or not | `LiveAtRest`, 13 states |
| `stays-with-the-one-that-answers` | `n2r1-wipe` | `Talks <- TalksToOne`: a requester tells its number to the first node that answers, and to no other | `HeardAtRest`, 10 states |
| `accept-alone` | `n2r1-wipe` | `Enough <- EnoughOne`: one node that wrote a request is enough | `LiveAtRest`, 7 states |
| `accept-alone-stop` | `n3r1-stop` | `Enough <- EnoughOne`: the same, with a node that stops for good | `LiveAtRest`, 8 states |
| `accept-one-fewer` | `n3r1-wipes2-m3` | `Enough <- EnoughButOne`: one fewer than MIN is enough | `LiveAtRest`, 11 states |
| `never-again` | `n3r1-wipes2-m2` | `Admits <- AdmitsOnce`: a request once accepted is not taken again | `HeardAtRest`, 12 states |
| `number-not-raised` | `n3r2` | `Next1 <- NextSame`: a request takes the greatest number reported, not one more | `KeepsPlace`, 6 states |
| `number-of-its-own` | `n3r2` | `Next1 <- NextOfItsOwn`: a requester takes one more than the numbers it used, whatever is reported | `KeepsPlace`, 6 states |
| `number-used-again` | `n2r1q2-restarts` | `Next1 <- NextOfTheReport`: a requester takes one more than what is reported, whatever it used | `IdealSafe`, 8 states |
| `reports-unheard` | `n3r2-wipe` | `Reports <- ReportsAlways`: a node reports a number with no other node heard | `KeepsPlace`, 7 states |
| `reports-cells-alone` | `n3r2-wipe` | `Report <- ReportOfCells`: a node reports the greatest number of its cells, not what others reported to it | `KeepsPlace`, 8 states |

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/queue/worlds/n2r1-wipe -lncheck final
docker exec -w $PWD oldnet spec/run.sh 2-decisions/queue/broken/ended-not-answered
```
