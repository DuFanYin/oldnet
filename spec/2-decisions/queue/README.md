# spec/2-decisions/queue/

`Queue.tla` checks how a request comes in, waits its turn and ends, with no node in a place of its own: any node that hears a requester gives its request a row, each node computes the request of its queue whose row comes first, but for those another node says it holds every token of, and the others wait, their heads kept. It checks four things:

1. **the head**: what each node keeps of a request in its storage (the request itself, its row, the tokens made), and that two copies of it join, neither overwriting the other;
2. **the lane**: the request whose row comes first is computed, and the others wait; every request keeps its place; and a node is not taken off its request by one that is computed already;
3. **who admits**: any node; the node the requester talks to says "accepted" once it and `M` other nodes (all it hears, when they are fewer) wrote the request with its row;
4. **what a node remembers of what ended**, and how it tells it (`KEPT`, `TOLD`): see "What a node remembers of what ended".

**These are the rules as they were when nodes gave a request its row.** They have changed since: a requester numbers its requests itself, the number is the request's place, and the requester counts for itself how many nodes wrote it. No node gives a row, and a head keeps one number of each requester. A model of those rules is to take the place of this one.

## The model

There is no time and no messages, only the order of events. To hear is an act: node `n` joins into its head what another node says that is up and on the same side of a cut (`Hear`). What a node says is what it has written: the row of one request it holds, with the request itself (which it holds, as the row is written); which requests ended (relayed); and the greatest number it saw. The row may not count yet at the hearer, the request itself not having come; the rest of the word does, the greatest number with it. Every request it holds has its turn, those computed to their last token too (`Saying`): else a node that never heard of one, computed behind a cut, would go on not knowing of it. The tokens of a request a node holds a row of it asks for by name, of a node that has more of them (`TakeTokens`; how, is `../../4-exchange/taking/`). How many it has goes with what a node says; that is taken as known to all that hear it at once. A word on its way is late: until it comes a node may compute what another has computed. At rest every word is heard. A token is made by `S` nodes at once (one a shard of one stage), up, on one side, each computing the request (`Make`). With `S = 1` a node computes, at each step, what its queue puts first; with `S > 1` each node holds a run of its own (the KV cache), and takes up the run of the request its queue puts first as a step of its own (`Switch`), so the nodes that are to make a token together may for a while hold different runs.

A node's head is in two places: `mem[n]`, what it put in its storage and acts on, and `disk[n]`, what is written, which is what it says, gives and is counted for. A stop loses what was put and not written (`Stop` sets `mem` back to `disk`); `Write` is the storage's answer. In a world with no stop the two are the same and a put is written at once (`LATE = FALSE`).

A requester talks to any node, now one, now another (`TALKALL`), so two nodes may each give its request a row, on one side of a cut or on both; or, in a smaller world, requester `q` to node `q` alone. A node that stopped starts again (`BACK`), or stays down for good.

| variable | what it is |
|---|---|
| `mem[n]`, `disk[n]` | the head as put, and as written: `adm[r]` the number of request `r`'s row (0: none), `body` the requests whose request itself it holds, `tok[r]` the tokens of `r`, `ended[q]` requester `q`'s requests up to this number ended, `top` the greatest number it saw, `low` a floor (the rule keeps none; a broken variant does) |
| `run[n]` | with `S > 1`: the request whose run `n` holds |
| `heard[n]` | `n` heard another node since it last started, or since its storage was last emptied |
| `gone[n]` | (a record) the requests `n` let go of as ended, or wrote that they ended, since its storage was last emptied |
| `known` | (a record) the greatest number that was written at every node when a storage was emptied |
| `want[q]`, `saying[q]`, `took[r]` | the requester: the number of its request; it talks, saying it wants it; how many of request `r`'s tokens it took, from the first on (`Finished(q)`: all of the one it wants) |
| `accepted` | (a record) the requests whose requesters were told "accepted" |
| `stops`, `cuts`, `wipes` | the faults so far |

The rules, each one operator:

| rule | operator | what it says |
|---|---|---|
| a row counts only with the request itself | `WithBody` | a row of a request not ended is heard together with the request itself, of the node that says it, or not at all, and a request is queued only with it |
| what is queued | `Queued` | a row, the request itself, its last token not made, not ended |
| what it is to compute | `ToCompute`, `WholeElsewhere` | what is queued, but for those a node that is up and heard says it holds every token of: their tokens are there to be taken. When that node stops, is emptied or is cut off, they are to be computed again |
| which of them it computes | `LaneOf`, `FirstOf` | the one whose row comes first: the least number, of the same number the least name; whether its requester talks is not asked. With none to compute, it keeps the run it holds |
| switching drops the run alone | `Displace` | a node that takes up another request lets go of nothing of the head of the one it left, which stays queued |
| two copies join | `RowJoin`, `TokJoin` | two rows of one request to the smaller number, tokens to the more; rows of different requests each stand |
| what it says the row of | `Saying` | every request it holds, one at a time and each in its turn, computed to its last token or not; or none, where the request itself has not come |
| what ended | `EndedOf`, `JoinEnded` | ended is ended, relayed; a row (or the request itself) of a requester's request numbered `i` says its requests below `i` ended |
| what a node remembers of it | `Remember` | of every requester one number, for good (`KEPT = R`); with a bound, of the `KEPT` it heard of last (`Later`) |
| how it tells it | `Telling`, `TellingHeld` | of `TOLD` requesters at once, each in its turn (`TOLD = R`: of all); or to a node that holds a request of a requester's, of that requester alone |
| the head is in the storage | `Said`, `Recover` | a node says what it has written, and has all of it when it starts again |
| a new row | `Number`, `Admissible` | one greater than any number the node saw, which it keeps by itself; for a request it holds no row of, neither ended nor computed |
| who gives it | `MayGive` | any node, once it heard one other, however many are queued at it |
| "accepted" | `Wrote` | `M` other nodes the node hears, or all it hears when they are fewer, wrote the request and its row, and so did it |

| action | what it does |
|---|---|
| `Hear(n, m)` | `n` joins what `m` says into its head, with the row of any one request `m` holds |
| `TakeTokens(n, m, r)` | `n`, which holds a row of `r`, takes the tokens of `r` that `m` has more |
| `Fetch(n, m, r)` | `n`, which holds a row of `r` and not the request itself, takes it of `m`; never possible under the rule (a row comes with the request itself), only in the variant `row-alone` |
| `Write(n)` | what `n` put is written (`LATE`) |
| `Switch(n)` | with `S > 1`: `n` takes up the run of the request it is to compute |
| `Make(G, r)` | the nodes of `G` make `r`'s next token, into their heads |
| `Give(n, r)` | `n`, which heard one other node, hears `r`'s requester and gives `r` a row |
| `Accept(n, r)` | `n`, which wrote `r` and its row, tells `r`'s requester, talking to it, that `r` is accepted |
| `HearRequester(n, q)` | `n` hears `q` say the number it wants: `q`'s requests below it ended |
| `Start(q)`, `Resay(q)`, `Take(q)`, `SayEnded(q, n)` | the requester's: it starts its next request; it talks again; it takes the next token of its request of a node that has it written; it tells a node what it ended (the last two only with `ENDS`) |
| `Stop(n)`, `Restart(n)`, `Wipe(n)`, `Cut(X)`, `Heal` | at most `F` stops, of the nodes in `MORTAL`, each losing what was put and not written; a node starts again with what its storage holds (`BACK`); at most `WP` storages emptied; at most `CUTS` times the nodes of `X` (node 0 not among them) are cut off from the others; a cut heals |

`Network` is what the network does by itself: every act above but the requester's and the faults (`Restart` and `Heal` are the network's). Fairness, the premise of the liveness properties, is one: `WF_vars(Network)`. **Nothing of the requester's is fair**: after "accepted" it may never speak again. One weak fairness for all the network's acts is the same as one for each act, as every behavior has finitely many steps that are not stutters: what a node holds only grows, to a bound (a row comes or goes to a smaller number, the request itself and tokens come, what ended grows and lets the rest go, the greatest number grows), a node's run follows from what the nodes hold, the faults are bounded, and a requester has `Q` requests at most. So a behavior comes to rest, `AtRest` (`~ENABLED Network`), and may stay there for good; each liveness property holds if and only if what it asks for holds in every state at rest, which is an invariant and is checked far faster. `Rests` (`<>[]AtRest`) checks the premise where the worlds are small, and there the liveness properties and the invariants are both checked.

Not modelled: shards, stages and where each node is (any `S` nodes make a token); the logs, replay and the KV cache's content (`Keep`); that a node knows how many tokens another holds as of the last word it heard of it, not as of now; that a node's word that it wrote a request is older than the "accepted" it is counted for (the node and `M` others each wrote it, at whatever time, so `M` storages emptied leave one); a requester whose numbers go back; a stream of requests without end (`KeepsPlace` is what such a stream leans on: nothing given later goes before a request whose number came to all); what each switch of a run costs.

## What a node remembers of what ended

A node keeps in its storage, of each requester, one number: its requests up to that one ended. The rule is that it keeps it of every requester, for good. The plainest bound on it (`KEPT < R`: of the so many requesters it heard of last) was tried in its place, and with no fault at all an ended request comes back (`forgets`): of two that end one shortly after the other, a node lets go of the first word before every node was told of it, and a node that still holds that request says its row.

**No rule with a bound keeps both `NoneRevived` and `Live`** (an argument, not a check). A node comes back and says the row of a request that no node in reach holds or remembers. Either the request ended while that node was away, and the others let go of it and forgot; or it was admitted and accepted on that node's side, and its requester is silent. The others see the same thing in both. In the first the request is to be let go of, in the second it is to be computed. To let such a row go is `floor`, which fails `Live`; to compute it brings the ended one back.

Kept of every requester, it leans on nothing, and is a requester's name and a number each. What is bounded is how much of it is said at once, and that needs no more than that each requester's has its turn (`n3r2-told1`, `n3r2-cut-told1`; always the same ones: `tells-the-same`). Less still is enough: a node says it only to a node that holds a request of that requester, as an answer (`TellingHeld`: `n3r2-answers`, `n3r2-cut-answers`). Then what is said goes by the requests a node holds, not by the requesters there ever were. A node that holds nothing of a request may not learn that it ended (`ToldAll` does not hold); what matters does: no node goes on holding a request that some node knows ended (`LetGoAtRest`). For that a node must be answered for every request it holds, those computed to their last token too (`answers-rows-alone`).

## Properties

| property | kind | what it says |
|---|---|---|
| `Live`, `LiveAtRest` | liveness, and its invariant at rest | an accepted request is computed to its last token, written in the storage of a node that is up, or its requester ends it: whether the requester speaks or not |
| `Heard`, `HeardAtRest` | liveness, invariant | a requester that goes on talking is in the end told its request is accepted, or the request is computed |
| `Drains`, `DrainsAtRest` | liveness, invariant | no lane is taken for ever: in the end nothing is queued at any node that is up |
| `KeepsPlace` | invariant | once a number is written at every node, no row given later is of that number or a smaller one: what is queued before a request whose number came to all only grows less |
| `NoNeedlessSwitch` | action | a node is taken off a request it is still to compute only for another it is to compute, never for one a node it hears says it holds every token of: it would let go of its run (the KV cache), and take up in its place one of which it only wants the tokens |
| `ToldAll`, `ToldAllAtRest` | liveness, invariant | that a request ended comes to every node that is up |
| `LetGoAtRest` | invariant | at rest no node holds a request that some node knows to have ended |
| `Rests` | liveness | a behavior comes to rest and stays there (what the invariants stand on) |
| `ToldGrows` | action | what a node has written only grows (unless its storage is emptied): the greatest number; a request's row comes, or is joined to a smaller number, and its tokens grow, unless it ended |
| `EndedStays` | action | what a node has written ended stays ended, across stops (unless its storage is emptied) |
| `NoneRevived` | invariant | a request a node let go of as ended does not come back to it (unless its storage is emptied) |
| `IdealSafe` | refinement | of each request, `../../1-observed/ideal/Ideal.tla` with `delivered <- took[r]`: its requester gets its tokens one after another. It holds by how `Take` is written, and fixes what the words of `Ideal` mean here; that each token is right is taken for granted (a value's name fixes its bits) |
| `IdealLive` | refinement, liveness | a requester that goes on wanting its request for good, and takes the tokens there are, gets every one of them, whether it goes on talking or not |

`LiveAtRest` asks a little more than `Live` where storages are emptied or a node stops for good: the tokens written of a request must still be with a node at rest.

## Worlds

One request a requester of one token (but where said). "At rest" is the invariants (those at rest, `NoneRevived`, `KeepsPlace`) with `ToldGrows`, `EndedStays` and `NoNeedlessSwitch`; "all" is those, the four liveness properties, `Rests`, `IdealSafe` and `IdealLive`. TLC, breadth first, 8 workers on 4 cores of a busy machine, at most 13 minutes each, liveness checked once at the end; no violation in any.

| world | what it is | checks | distinct states | depth | time |
|---|---|---|---:|---:|---:|
| `n3r2` | 3 nodes, 2 requesters, each talking to a node of its own; no fault | all | 53,484 | 21 | 3 min 33 s |
| `n3r2-restart` | as `n3r2`; a node a requester talks to stops and starts again; no requester takes its tokens or ends its request | at rest | 1,259,354 | 30 | 3 min 52 s |
| `n3r2-stop` | as `n3r2`; node 2, which no requester talks to, stops for good, with a request computed, it may be, that the others left to it | at rest | 3,001,832 | 32 | 8 min 58 s |
| `n3r2-cut` | as `n3r2`; the nodes are parted once into two sides, each giving rows alone, and joined again | at rest | 290,068 | 24 | 33 s |
| `n3r2-wipe` | as `n3r2`; one storage emptied, and its node counts numbers from nothing | at rest | 2,949,920 | 27 | 12 min 27 s |
| `n3r2s2-cut` | as `n3r2-cut`, and a token takes two nodes | at rest | 405,341 | 31 | 41 s |
| `n3r2-told1` | as `n3r2`; a node says at once what one requester ended, each in its turn | at rest | 53,484 | 21 | 13 s |
| `n3r2-cut-told1` | as `n3r2-cut`, the same | at rest | 290,068 | 24 | 51 s |
| `n3r2-answers` | as `n3r2`; a node says what a requester ended only to a node that holds a request of its | at rest but `ToldAllAtRest` | 53,484 | 23 | 10 s |
| `n3r2-cut-answers` | as `n3r2-cut`, the same | at rest but `ToldAll` | 290,068 | 24 | 35 s |
| `n2r1q2-restarts` | 2 nodes, 1 requester with two requests, talking to either (a request may be given two rows); both nodes stop and start again | all | 310,953 | 31 | 3 min 24 s |
| `n2r1t2-restarts` | the same with one request of two tokens | all | 46,473 | 23 | 18 s |
| `n2r1-wipe` | 2 nodes, 1 requester talking to either; one storage emptied | all but `ToldAll` as a liveness property (the one node told that a request ended may be the one emptied) | 1,710 | 16 | 2 s |
| `n2r1t2-wipe` | the same with two tokens: the node emptied may have fewer of them than the requester took | the same | 4,747 | 18 | 3 s |
| `n2r2s2-cut` | 2 nodes, 2 requesters talking to either; a token takes both nodes; parted once | all | 78,271 | 26 | 1 min 17 s |
| `n2r2s2-restart` | 2 nodes, 2 requesters, each talking to a node of its own; a token takes both nodes; one of them stops and starts again | at rest | 116,161 | 34 | 8 s |
| `n3r1-cut` | 3 nodes, 1 requester talking to any, on either side of a cut, so that each side may give its request a row and say "accepted"; two tokens | all | 236,420 | 23 | 3 min 50 s |
| `n3r1-stop` | 3 nodes, 1 requester talking to any; one node stops for good, the one that gave the row or said "accepted" among them | at rest | 821,206 | 26 | 1 min 38 s |
| `n3r1-wipes2-m2` | 3 nodes, 1 requester talking to any; "accepted" once 2 other nodes wrote it; two storages emptied | at rest but `KeepsPlace` (two nodes emptied may hear one another alone, and number from nothing) | 386,622 | 25 | 38 s |
| `n3r1-wipes2-m1` | the same with "accepted" once 1 other node wrote it | at rest but `LiveAtRest`, `KeepsPlace` | 414,194 | 26 | 39 s |

`n3r1-wipes2-m1-hole` is the world above it asked for `LiveAtRest`, which fails, in 11 states: node 0 gives the row, another writes it, node 0 says "accepted", and the storages of both are emptied before the third node hears of it. `M` other nodes stand for `M` storages emptied, not more. The request is lost only until its requester asks for it again (`HeardAtRest`, which holds there; `never-again`).

## Broken variants

In `broken/QueueBroken.tla` (which extends `Queue`), swapped in by a configuration in `broken/` named for it; each fails the property its configuration names.

| configuration | on | swapped in | fails |
|---|---|---|---|
| `greatest-replaces` | `n3r2` | `LaneOf <- LaneOfGreatest`, `MayGive <- MayGiveIfFree`: the greater row takes the lane, and a node gives a row only while its lane is empty | `LiveAtRest`, 16 states: with no fault: two nodes give two requests a row of the same number at once; once each hears the other, the one of the greater name takes the lane and is computed, and the other, accepted, never is |
| `unanswered` | `n3r2` | the same two, looked at from the requester's side | `IdealLive`: a requester that wants its request for good and takes what there is never gets a token |
| `floor` | `n3r2-cut` | `Normalize <- NormalizeFloor`: a node keeps a floor, the row of the last request it holds computed, and lets go of the rows below it | `LiveAtRest`, 14 states: two requests get a row of the same number; the one of the greater name is computed first, by the node that gave it, and the floor rises to its row; the other, accepted, is let go of everywhere |
| `finish-first` | `n2r2s2-cut` | `LaneOf <- LaneOfHolding`: the run a node holds is computed to its last token before it takes up another | `LiveAtRest`, 12 states: the two nodes each give a request a row of the same number and take up its run; once each hears the other neither switches, and a token takes both |
| `queued-alone` | `n3r2` | `LaneOf <- LaneOfQueued`: a node computes the first of its queue, whoever says it holds every token of it | `NoNeedlessSwitch`, 10 states: two nodes give two requests a row of the same number; one computes its own to the last token; the other, computing its own, hears that row, which comes first, and leaves what it computes for it |
| `ties-unshared` | `n2r2s2-cut` | `LaneOf <- LaneOfTies`: of the same number, a node of an odd id takes the greater name first | `LiveAtRest`, 13 states: the same, as the two nodes put the two requests of one number in opposite orders |
| `switch-drops-head` | `n3r2s2-cut` | `Displace <- DisplaceDrop`: a node that takes up another request lets go of the head of the one it computed | `LiveAtRest`, 19 states: two nodes compute an accepted request; one that comes first is heard of, they switch to it and let go of the first one's head, which the third node never held |
| `yield-to-silent` | `n3r2` | `LaneOf <- LaneOfTalking`: a request is computed only while its requester talks | `LiveAtRest`, 9 states: a requester told "accepted" falls silent, and its request is never computed |
| `row-alone` | `n2r1-wipe` | `WithBody <- WithBodyNot`: a row counts without the request itself, heard alone and queued alone (the request itself is taken later, `Fetch`) | `DrainsAtRest`, 8 states: one node gives a row and the other hears the row alone; the first one's storage is emptied and it hears the row back; the row is queued at both nodes, and the request itself is nowhere |
| `accept-on-put` | `n2r1q2-restarts` | `Said <- SaidPut`: a node says and is counted for what it put, written or not | `LiveAtRest`, 11 states: a request is accepted on what two nodes put, and both stop before it is written |
| `accept-alone` | `n2r1-wipe` | `Wrote <- WroteSelf`: "accepted" once the node itself wrote the request and its row | `LiveAtRest`, 8 states: a node gives a row, writes it and says "accepted"; its storage is emptied before the other node heard of it |
| `accept-alone-stop` | `n3r1-stop` | the same | `LiveAtRest`, 9 states: the node that said "accepted" stops for good before another heard of the request |
| `head-in-memory` | `n2r1q2-restarts` | `Recover <- RecoverNone`: the head is in memory alone | `LiveAtRest`, 12 states: a request is accepted, both nodes stop and start again, and neither knows of it |
| `ended-in-memory` | `n2r1q2-restarts` | `Recover <- RecoverEndedNot`: that a request ended is in memory alone | `EndedStays`, 7 states: a node knows a request ended, stops and starts again, and knows it no more |
| `join-overwrites` | `n3r2` | `RowJoin`, `JoinEnded`, `TokJoin <- ...Overwrites`: a node that hears another takes what that one says in the place of its own | `ToldGrows`, 8 states: a node that has a token hears one that has none, and its token is gone |
| `joins-to-the-greater` | `n3r1-cut` | `RowJoin <- RowJoinGreater`: two rows of one request join to the greater number | `ToldGrows`, 7 states: a request given two rows goes back behind those between them |
| `number-not-raised` | `n3r2` | `Number <- NumberSame`: a new row takes the greatest number the node saw, not one greater | `KeepsPlace`, 6 states: a number is known at every node, and the next row is given that very number: of a smaller name, it goes first |
| `number-from-rows` | `n3r2` | `Number <- NumberFromRows`: the greatest number is not kept by itself, a new row takes one greater than those of the rows the node holds | `KeepsPlace`, 7 states: a node heard a number and not its row, and gives that number again |
| `gives-unheard` | `n3r2-wipe` | `MayGive <- MayGiveAlways`: a node gives a row with no other node heard | `KeepsPlace`, 9 states: a node whose storage was emptied numbers from nothing, before every request that waits |
| `never-again` | `n3r1-wipes2-m1` | `Admissible <- AdmissibleOnce`: a request once accepted is given no row again | `HeardAtRest`, 12 states: every node that wrote a request is emptied; its requester asks anew, for ever |
| `ended-not-relayed` | `n3r2` | `JoinEnded <- JoinEndedNot`: what a node hears of what ended is not joined | `ToldAllAtRest`, 11 states: a requester tells one node it ended its request, and the others never learn it |
| `forgets` | `n3r2` | `KEPT = 1`: a node remembers what one requester ended, the last it heard of | `NoneRevived`, 16 states: no fault: two requests end one after the other; the node that was told of both forgets the first, and takes that request up again of a node that still holds it |
| `tells-the-same` | `n3r2-told1` | `Telling <- TellingTheSame`: a node says what one requester ended, always the same one | `ToldAllAtRest`, 16 states: the other requester's never gets out |
| `answers-rows-alone` | `n3r2-answers` | `Telling <- TellingRow`: a node says what a requester ended only to a node whose queue puts a request of its first | `LetGoAtRest`, 11 states: two nodes hold a request computed to its last token, which is in neither's queue, and are never told that it ended |

A rule with no variant: a row of a requester's request says its earlier ones ended (`EndedOf`). Without it (`EndedOf <- EndedTold`, on `n2r1q2-restarts` with no fault, 828,492 distinct states, checked at rest) nothing fails: what a requester says it wants comes to a node that hears it, and is relayed. The rule lets a node let go of a head as it hears the next one's row, with nobody told.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/queue/worlds/n3r2 -lncheck final
docker exec -w $PWD oldnet spec/run.sh 2-decisions/queue/broken/greatest-replaces
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`. `-lncheck final` checks liveness once, at the end. The worlds checked at rest alone take minutes; the others seconds.
