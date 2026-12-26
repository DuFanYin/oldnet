# spec/2-decisions/queue/

`Queue.tla` checks a lane in which requests wait their turn instead of being pushed out of it, and an admission that leans on no role. It starts from `Head` (`../head/`), whose one lane holds the admission of the greatest number: there, two admissions of the same number (across a cut, or of a coordinator that stopped before it told anyone) push one accepted request out of the lane, and it waits for its requester to speak again. Here every row a node hears stands, one a request, and each node computes the request of its queue whose row comes first. It checks three things that can be decided apart:

1. **the lane**: the request whose row comes first is computed, and the others wait, their heads kept; with a coordinator that admits as in `Head` (`ANY = FALSE`);
2. **who admits**: no role at all; any node that hears a requester gives its request a row, and the node it talks to says "accepted" once `M` other nodes wrote it (`ANY = TRUE`);
3. **what a node remembers of what ended**, and how it tells it (`KEPT`, `TOLD`): see "What a node remembers of what ended".

## The model

There is no time and no messages, only the order of events. To hear is an act: node `n` joins into its head what another node says that is up and on the same side of a cut (`Hear`). What a node says is what it has written: the row of the request its queue puts first, with the request itself (which it holds, as the row is written), the tokens of the requests the hearer holds a row of (asked for by name, `Taken`, `../../4-exchange/taking/`), which requests ended (relayed) and the greatest number it saw. The rows queued behind the first are not said until they come first. A token is made by `S` nodes at once (one a shard of one stage), up, on one side, on no role, each computing the request (`Make`). With `S = 1` a node computes, at each step, what its queue puts first; with `S > 1` each node holds a run of its own (the KV cache), and takes up the run of the request its queue puts first as a step of its own (`Switch`), so the nodes that are to make a token together may for a while hold different runs.

A node's head is in two places: `mem[n]`, what it put in its storage and acts on, and `disk[n]`, what is written, which is what it says, gives and is counted for. A stop loses what was put and not written (`Stop` sets `mem` back to `disk`); `Write` is the storage's answer. In a world with no stop the two are the same and a put is written at once (`LATE = FALSE`).

| variable | what it is |
|---|---|
| `mem[n]`, `disk[n]` | the head as put, and as written: `adm[r]` the number of request `r`'s row (0: none), `body` the requests whose request itself it holds, `tok[r]` the tokens of `r`, `ended[q]` requester `q`'s requests up to this number ended, `top` the greatest number it saw, `low` a floor (the rule keeps none; a broken variant does) |
| `run[n]` | with `S > 1`: the request whose run `n` holds |
| `heard[n]` | with `ANY`: `n` heard another node since its storage was last emptied |
| `gone[n]` | (a record) the requests `n` let go of as ended, or wrote that they ended, since its storage was last emptied |
| `role` | the coordinator's role (none with `ANY`) |
| `want[q]`, `saying[q]`, `took[r]` | the requester: the number of its request; it talks, saying it wants it; how many of request `r`'s tokens it took, from the first on (`Finished(q)`: all of the one it wants) |
| `accepted` | (a record) the requests whose requesters were told "accepted" |
| `stops`, `cuts`, `wipes` | the faults so far |

The rules, each one operator:

| rule | operator | what it says |
|---|---|---|
| a row counts only with the request itself | `WithBody` | a row of a request not ended is heard together with the request itself, of the node that says it, or not at all, and a request is queued only with it |
| what is queued | `Queued` | a row, the request itself, its last token not made, not ended |
| what a node computes | `LaneOf`, `First` | the request of its queue whose row comes first: the least number, of the same number the least name |
| switching drops the run alone | `Displace` | a node that takes up another request lets go of nothing of the head of the one it left, which stays queued |
| two rows of one request | `RowJoin` | join to the smaller number; rows of different requests each stand |
| what ended | `EndedOf`, `JoinEnded` | ended is ended, relayed; a row (or the request itself) of a requester's request numbered `i` says its requests below `i` ended |
| what a node remembers of it | `Remember` | of every requester one number, for good (`KEPT = R`); with a bound, of the `KEPT` it heard of last (`Later`) |
| how it tells it | `Telling`, `TellingHeld` | of `TOLD` requesters at once, each in its turn (`TOLD = R`: of all); or to a node that holds a request of a requester's, of that requester alone |
| what a node says | `Said` | what it has written |
| a new row | `Number`, `Admissible` | one greater than any number the node saw; for a request it holds no row of, neither ended nor computed |
| the coordinator's admission (`ANY = FALSE`) | `Settled`, `Free` | once it heard every node it takes as up, while nothing is queued in its own head |
| any node's (`ANY = TRUE`) | `MayGive`, `QC` | once it heard one other node; not while `QC` requests are queued at it |
| "accepted" | `Wrote` | with `ANY`, `M` other nodes the node hears wrote the request and its row; else every node the coordinator takes as up did |

| action | what it does |
|---|---|
| `Hear(n, m)` | `n` joins what `m` says into its head |
| `Fetch(n, m, r)` | `n`, which holds a row of `r` and not the request itself, takes it of `m`; never possible under the rule (a row comes with the request itself), only in the variant `row-alone` |
| `Write(n)` | what `n` put is written (`LATE`) |
| `Switch(n)` | with `S > 1`: `n` takes up the run of the request its queue puts first |
| `Make(G, r)` | the nodes of `G` make `r`'s next token, into their heads |
| `Admit(c, r)` | coordinator `c`, settled, with nothing queued in its head, gives `r`, whose requester says it wants it, a row |
| `Give(n, r)` | with `ANY`: `n`, which heard one other node, hears `r`'s requester and gives `r` a row |
| `Accept(n, r)` | `n` (the coordinator, or with `ANY` any node), which wrote `r` and its row, tells `r`'s requester, talking to it, that `r` is accepted |
| `TakeOver(n)`, `StepDown(c)` | without `ANY`: no coordinator is heard, `n` takes the role; a coordinator hears one of a greater id, it steps down |
| `HearRequester(n, q)` | a node (the coordinator, or with `ANY` any node) hears `q` say the number it wants: `q`'s requests below it ended |
| `Start(q)`, `Resay(q)`, `Take(q)`, `SayEnded(q, n)` | the requester's: it starts its next request; it talks again; it takes the next token of its request of a node that has it written; it tells a node what it ended (the last two only with `ENDS`) |
| `Stop(n)`, `Restart(n)`, `Wipe(n)`, `Cut(X)`, `Heal` | at most `F` stops, of the nodes in `MORTAL`, each losing what was put and not written; a node starts again with what its storage holds; at most `WP` storages emptied; at most `CUTS` times the nodes of `X` (node 0 not among them) are cut off from the others; a cut heals |

`Network` is what the network does by itself: every act above but the requester's and the faults (`Restart` and `Heal` are the network's). Fairness, the premise of the liveness properties, is one: `WF_vars(Network)`. **Nothing of the requester's is fair**: after "accepted" it may never speak again. One weak fairness for all the network's acts is the same as one for each act, as every behavior has finitely many steps that are not stutters: what a node holds only grows, to a bound (a row comes or goes to a smaller number, the request itself and tokens come, what ended grows and lets the rest go, the greatest number grows), a node's run and the role follow from it, the faults are bounded, and a requester has `Q` requests at most. So a behavior comes to rest, `AtRest` (`~ENABLED Network`), and may stay there for good; each liveness property holds if and only if what it asks for holds in every state at rest, which is an invariant and is checked far faster. `Rests` (`<>[]AtRest`) checks the premise where the worlds are small, and there the liveness properties and the invariants are both checked.

Not modelled: several lanes; shards, stages and where each node is (any `S` nodes make a token); the logs, replay and the KV cache's content (`Keep`); the told count of tokens made (a node's tokens are asked for by name; the count that says when to ask is not a decision of its own); a requester whose numbers go back; a stream of requests without end (so whether a requester that waits while the queues are full ever gets in is not checked); what each switch of a run costs.

## What a node remembers of what ended

A node keeps in its storage, of each requester, one number: its requests up to that one ended. The rule is that it keeps it of every requester, for good. The plainest bound on it (`KEPT < R`: of the so many requesters it heard of last) was tried in its place, and with no fault at all an ended request comes back (`forgets`): of two that end one shortly after the other, a node lets go of the first word before every node was told of it, and a node that still holds that request says its row.

**No rule with a bound keeps both `NoneRevived` and `Live`** (an argument, not a check). A node comes back and says the row of a request that no node in reach holds or remembers. Either the request ended while that node was away, and the others let go of it and forgot; or it was admitted and accepted on that node's side, and its requester is silent. The others see the same thing in both. In the first the request is to be let go of, in the second it is to be computed. To let such a row go is `floor`, which fails `Live`; to compute it brings the ended one back.

Kept of every requester, it leans on nothing, and is a requester's name and a number each. What is bounded is how much of it is said at once, and that needs no more than that each requester's has its turn (`coord-n3r2-told1`, `coord-n3r2-cut-told1`; always the same ones: `tells-the-same`). Less still is enough: a node says it only to a node that holds a request of that requester, as an answer (`TellingHeld`: `coord-n3r2-answers`, `coord-n3r2-cut-answers`, `any-n3r2-cut-answers`). Then what is said goes by the requests a node holds, not by the requesters there ever were. A node that holds nothing of a request may not learn that it ended (`ToldAll` does not hold); what matters does: no node goes on holding a request that some node knows ended (`LetGoAtRest`). For that a node must be answered for every request it holds, those computed to their last token too, which it does not say as a row it is to compute (`answers-rows-alone`).

## Properties

| property | kind | what it says |
|---|---|---|
| `Live`, `LiveAtRest` | liveness, and its invariant at rest | an accepted request is computed to its last token, written in a node's storage, or its requester ends it: whether the requester speaks or not |
| `Heard`, `HeardAtRest` | liveness, invariant | a requester that goes on talking is in the end told its request is accepted, or the request is computed |
| `Drains`, `DrainsAtRest` | liveness, invariant | no lane is taken for ever: in the end nothing is queued at any node that is up (`DrainsAtRest`: at any node) |
| `ToldAll`, `ToldAllAtRest` | liveness, invariant | that a request ended comes to every node that is up (at rest: every node) |
| `Rests` | liveness | a behavior comes to rest and stays there (what the invariants stand on) |
| `ToldGrows` | action | what a node has written only grows (unless its storage is emptied): the greatest number; a request's row comes, or is joined to a smaller number, and its tokens grow, unless it ended |
| `EndedStays` | action | an ended request is not brought back to life: what a node has written ended stays ended (unless its storage is emptied) |

| `NoneRevived` | invariant | a request a node let go of as ended does not come back to it (unless its storage is emptied) |
| `LetGoAtRest` | invariant | at rest no node holds a request that some node knows to have ended |
| `IdealSafe` | refinement | of each request, `../../1-observed/ideal/Ideal.tla` with `delivered <- took[r]`: its requester gets its tokens one after another. It holds by how `Take` is written, and fixes what the words of `Ideal` mean here; that each token is right is taken for granted (a value's name fixes its bits) |
| `IdealLive` | refinement, liveness | a requester that goes on wanting its request for good, and takes the tokens there are, gets every one of them, whether it goes on talking or not |

`LiveAtRest` asks a little more than `Live` where storages are emptied: the tokens written of a request must still be in a storage at rest. `Head`'s `LaneKept` (one request in the lane at a time) is not a property of this rule: two requests may each be queued, and two nodes may for a while compute different ones.

## Worlds

One token a request (two where the name says `t2`), one request a requester (but where said); `coord-` a coordinator admits and every requester talks to it; `any-` any node gives a row, and a requester talks to every node (`TALKALL`) or requester `q` to node `q` alone. "At rest" is the four invariants at rest; "all" is those, the four liveness properties, `Rests`, `ToldGrows` and `EndedStays`.

| world | what it is | checks |
|---|---|---|
| `coord-n3r2` | 3 nodes, 2 requesters; no fault | all, `NoneRevived`, `IdealSafe`, `IdealLive` |
| `coord-n3r2-restart` | as `coord-n3r2`; any one node stops and starts again, the coordinator too: `Head`'s `n3r2-restart-hole` | at rest, `ToldGrows`, `EndedStays` |
| `coord-n3r2-cut` | as `coord-n3r2`; the nodes are parted once into two sides, each with its coordinator, and joined again: `Head`'s `n3r2-cut-hole` | at rest, `ToldGrows`, `EndedStays`, `NoneRevived` |
| `coord-n2r1q2-restarts` | 2 nodes, 1 requester with two requests one after the other; both nodes stop and start again | all, `NoneRevived`, `IdealSafe`, `IdealLive` |
| `coord-n2r1t2-restarts` | 2 nodes, 1 requester with one request of two tokens; both nodes stop and start again | all, `NoneRevived`, `IdealSafe`, `IdealLive` |
| `coord-n2r1-wipe` | 2 nodes, 1 requester; one storage emptied | all but `ToldAll` (the one node told that a request ended may be the one emptied), `IdealSafe`, `IdealLive` |
| `coord-n2r1t2-wipe` | as `coord-n2r1-wipe`, with two tokens: the node emptied may have fewer of them than the requester took | the same |
| `coord-n3r2s2-restart` | as `coord-n3r2-restart`, and a token takes both nodes off the role | at rest, `ToldGrows`, `EndedStays` |
| `coord-n3r2-told1` | as `coord-n3r2`; a node says at once what one requester ended, each in its turn | all, `NoneRevived` |
| `coord-n3r2-cut-told1` | as `coord-n3r2-cut`, the same | at rest, `ToldGrows`, `EndedStays`, `NoneRevived` |
| `coord-n3r2-answers` | as `coord-n3r2`; a node says what a requester ended only to a node that holds a request of its, and the coordinator is settled by the numbers alone (`SettledOfNumbers`), as it may never be told the rest | all but `ToldAll`; `LetGoAtRest`, `NoneRevived` |
| `coord-n3r2-cut-answers` | as `coord-n3r2-cut`, the same | at rest but `ToldAll`, `ToldGrows`, `EndedStays`, `LetGoAtRest`, `NoneRevived` |
| `any-n3r2-cut-answers` | as `any-n3r2-cut`, the same | the same |
| `any-n3r2` | 3 nodes, 2 requesters, each talking to a node of its own; no fault | all |
| `any-n3r2-restart` | as `any-n3r2`; any one node stops and starts again | at rest, `ToldGrows`, `EndedStays` |
| `any-n3r2-cut` | as `any-n3r2`; parted once | at rest, `ToldGrows`, `EndedStays` |
| `any-n3r2-wipe` | as `any-n3r2`; one storage emptied, and its node counts numbers from nothing | at rest but `ToldAll`, `ToldGrows`, `EndedStays` |
| `any-n3r2s2-cut` | as `any-n3r2-cut`, and a token takes two nodes | at rest, `ToldGrows`, `EndedStays` |
| `any-n3r2-full` | as `any-n3r2`, and a node gives no row while one request is queued at it | all |
| `any-n2r1q2-restarts` | 2 nodes, 1 requester with two requests, talking to both (a request may be given two rows); both nodes stop and start again | all, `IdealSafe`, `IdealLive` |
| `any-n2r1-wipe` | 2 nodes, 1 requester talking to both; one storage emptied | all but `ToldAll` |
| `any-n2r2s2-cut` | 2 nodes, 2 requesters talking to both; a token takes both nodes; parted once | all |
| `any-n3r1-wipes2-m2` | 3 nodes, 1 requester talking to all; "accepted" once 2 other nodes wrote it; two storages emptied | all but `ToldAll` |
| `any-n3r1-wipes2-m1` | the same with "accepted" once 1 other node wrote it | `LiveAtRest`: fails |

## Broken variants

In `broken/QueueBroken.tla` (which extends `Queue`), swapped in by a configuration in `broken/` named for it. The first three are the lanes tried and dropped before this one.

| configuration | on | swapped in | result |
|---|---|---|---|
| `greatest-replaces` | `any-n3r2` | `LaneOf <- LaneOfGreatest`, `MayGive <- MayGiveIfFree`: `Head`'s lane, the greater row takes it, and a node gives a row only while its lane is empty | `LiveAtRest` violated, with no fault: two nodes give two requests a row of the same number at once; once each hears the other, the one of the greater name takes the lane and is computed, and the other, accepted, is never computed |
| `unanswered` | `any-n3r2` | the same two, looked at from the requester's side | `IdealLive` violated: a requester that wants its request for good and takes what there is never gets a token |
| `floor` | `coord-n3r2-cut` | `Normalize <- NormalizeFloor`: a node keeps a floor, the row of the last request it holds computed, and lets go of the rows below it | `LiveAtRest` violated: node 0, cut off alone with the role, admits and accepts requester 0's request; on the other side requester 1's, of the same number, is computed, and the floor rises to its row; once they join, requester 0's row is below the floor and let go, never computed |
| `finish-first` | `any-n2r2s2-cut` | `LaneOf <- LaneOfHolding`: the run a node holds is computed to its last token before it takes up another | `LiveAtRest` violated: the two nodes each give a request a row of the same number and take up its run; once each hears the other neither switches, and a token takes both |
| `ties-unshared` | `any-n2r2s2-cut` | `LaneOf <- LaneOfTies`: of the same number, a node of an odd id takes the greater name first | `LiveAtRest` violated: the same, as the two nodes put the two requests of one number in opposite orders |
| `switch-drops-head` | `any-n3r2s2-cut` | `Displace <- DisplaceDrop`: a node that takes up another request lets go of the head of the one it computed | `LiveAtRest` violated: two nodes compute an accepted request; a request of the same number and a smaller name comes, they switch to it and let go of the first one's head, which the third node never held |
| `row-alone` | `coord-n2r1-wipe` | `WithBody <- WithBodyNot`: a row counts without the request itself, heard alone and queued alone (the request itself is taken later, `Fetch`) | `DrainsAtRest` violated: the coordinator admits a request and the other node hears the row alone; the coordinator's storage is emptied and it hears the row back; the row is queued at both nodes, and the request itself is nowhere |
| `accept-on-put` | `coord-n2r1q2-restarts` | `Said <- SaidPut`: a node says and is counted for what it put, written or not | `LiveAtRest` violated: with the other node stopped, the coordinator admits a request, puts it, says "accepted", and stops before it is written |
| `accept-alone` | `any-n2r1-wipe` | `Wrote <- WroteSelf`: "accepted" once the node itself wrote the request and its row | `LiveAtRest` violated: a node gives a row, writes it and says "accepted"; its storage is emptied before the other node heard of it |
| `ended-not-relayed` | `coord-n3r2` | `JoinEnded <- JoinEndedNot`: what a node hears of what ended is not joined | `ToldAllAtRest` violated: a requester tells one node it ended its request, and the others never learn it |
| `forgets` | `coord-n3r2` | `KEPT = 1`: a node remembers what one requester ended, the last it heard of | `NoneRevived` violated, 15 states, no fault: two requests end one after the other; the node that was told of both forgets the first, and takes that request up again of a node that still holds it |
| `tells-the-same` | `coord-n3r2-told1` | `Telling <- TellingTheSame`: a node says what one requester ended, always the same one | `ToldAllAtRest` violated: the other requester's never gets out |
| `answers-rows-alone` | `coord-n3r2-answers` | `Telling <- TellingRow`: a node says what a requester ended only to a node that says a row of its, the one it is to compute | `LetGoAtRest` violated: two nodes hold a request computed to its last token, say nothing of it, and are never told that it ended |

## Rules with no variant here

Each was taken away (in `QueueBroken.tla`) and checked, at rest with `ToldGrows` and `EndedStays`, on the worlds named, whole; nothing fails. They are not needed for these properties; what each is for is said with it.

| rule taken away | swapped in | checked on (distinct states) | what it is for |
|---|---|---|---|
| a new row is one greater than any number seen | `Number <- NumberSame` | `coord-n3r2-restart` (804,607), `any-n3r2-cut` (69,660) | a row given after its giver heard of another comes after it, so a later request does not take a node off one being computed; and in a stream of requests without end (not checked) no request is put back again and again |
| the coordinator admits only while nothing is queued in its head | `Free <- FreeAlways` | `coord-n3r2-cut` (3,622,082) | none of these properties: a request admitted while another is queued waits behind it, its number being greater; with it, one request at a time is queued while nothing goes wrong |
| the coordinator admits once settled | `Settled <- SettledAlways` | `coord-n3r2-restart` (6,493,698) | none of these properties: a number used twice orders its two requests by name; with it, a number is used twice only where there are two coordinators |
| a node gives a row once it heard one other node | `MayGive <- MayGiveAlways` | `any-n3r2-wipe` (1,186,507) | a node whose storage was emptied numbers from nothing, and its request goes before every one queued: one switch more |
| a row of a requester's request says its earlier ones ended | `EndedOf <- EndedTold` | `coord-n2r1q2-restarts` (95,145), `any-n2r1q2-restarts` (929,273) | storage: a node lets go of the head of a request whose requester went on to the next without telling it; nothing here asks for a head to be let go |

That two rows of one request join to the smaller (`RowJoin <- RowJoinGreater`) is not checked: it was tried on `any-n3r2-cut` alone, where a request is never given two rows (its requester talks to one node), so the variant changed nothing there. Nor is `QC`, the bound on what is queued, which matters only for a stream of requests without end.

## Results

TLC, breadth first, 4 workers on a machine busy with other work; the worlds checked for "all" check liveness once at the end. Each world is checked whole, none timed out; the worlds have no violation but `any-n3r1-wipes2-m1`, which fails as said above (`M` other nodes stand for `M` storages emptied, not more); each broken variant fails the property its configuration names.

| configuration | distinct states | depth | time | result |
|---|---:|---:|---:|---|
| `coord-n3r2` | 3,730 | 20 | 34 s | no violation |
| `coord-n3r2-restart` | 5,536,596 | 39 | 7 min 46 s | no violation |
| `coord-n3r2-cut` | 1,455,789 | 29 | 2 min 6 s | no violation |
| `coord-n2r1q2-restarts` | 29,620 | 33 | 27 s | no violation |
| `coord-n2r1t2-restarts` | 4,933 | 25 | 5 s | no violation |
| `coord-n2r1-wipe` | 106 | 13 | 1 s | no violation |
| `coord-n2r1t2-wipe` | 208 | 14 | 6 s | no violation |
| `coord-n3r2s2-restart` | 4,249,548 | 43 | 6 min 54 s | no violation |
| `coord-n3r2-told1` | 4,560 | 20 | 5 s | no violation |
| `coord-n3r2-cut-told1` | 1,575,493 | 30 | 1 min 47 s | no violation |
| `coord-n3r2-answers` | 3,792 | 20 | 2 s | no violation |
| `coord-n3r2-cut-answers` | 1,469,821 | 29 | 1 min 12 s | no violation |
| `any-n3r2-cut-answers` | 214,945 | 24 | 14 s | no violation |
| `any-n3r2` | 42,993 | 21 | 48 s | no violation |
| `any-n3r2-restart` | 4,246,504 | 37 | 6 min 8 s | no violation |
| `any-n3r2-cut` | 214,965 | 23 | 16 s | no violation |
| `any-n3r2-wipe` | 945,184 | 26 | 1 min 11 s | no violation |
| `any-n3r2s2-cut` | 658,730 | 30 | 41 s | no violation |
| `any-n3r2-full` | 42,407 | 21 | 51 s | no violation |
| `any-n2r1q2-restarts` | 93,770 | 29 | 40 s | no violation |
| `any-n2r1-wipe` | 546 | 17 | under 1 s | no violation |
| `any-n2r2s2-cut` | 61,338 | 28 | 31 s | no violation |
| `any-n3r1-wipes2-m2` | 86,187 | 24 | 31 s | no violation |
| `any-n3r1-wipes2-m1` | 2,049 | 11 | under 1 s | `LiveAtRest` violated, 11 states: node 0 gives the row, node 1 writes it, node 0 says "accepted"; node 2 has not heard of it when the storages of nodes 0 and 1 are emptied |
| `greatest-replaces` (broken) | 11,406 | 16 | 2 s | `LiveAtRest` violated |
| `unanswered` (broken) | 14,277 | 15 | 4 s | `IdealLive` violated |
| `floor` (broken) | 25,232 | 14 | 2 s | `LiveAtRest` violated |
| `finish-first` (broken) | 3,393 | 13 | under 1 s | `LiveAtRest` violated |
| `ties-unshared` (broken) | 3,743 | 13 | 1 s | `LiveAtRest` violated |
| `switch-drops-head` (broken) | 277,907 | 20 | 14 s | `LiveAtRest` violated |
| `row-alone` (broken) | 129 | 6 | under 1 s | `DrainsAtRest` violated |
| `accept-on-put` (broken) | 1,131 | 9 | under 1 s | `LiveAtRest` violated |
| `accept-alone` (broken) | 243 | 8 | under 1 s | `LiveAtRest` violated |
| `ended-not-relayed` (broken) | 166 | 8 | under 1 s | `ToldAllAtRest` violated |
| `forgets` (broken) | 3,155 | 15 | 1 s | `NoneRevived` violated |
| `tells-the-same` (broken) | 2,781 | 14 | 0 s | `ToldAllAtRest` violated |
| `answers-rows-alone` (broken) | 250 | 8 | 1 s | `LetGoAtRest` violated |

The rows of what a node remembers and tells (`-told1`, `-answers`, `forgets` and those after it) were checked on 16 workers, with the worlds they stand on checked again: with `KEPT = R` and `TOLD = R` the model is the one first checked, and `coord-n3r2`, `coord-n2r1q2-restarts` and `coord-n3r2-cut` found the very same 3,730, 19,973 and 1,455,789 distinct states, `NoneRevived` holding. The other worlds were not run again.

In `coord-n3r2-restart` and `coord-n3r2-cut`, where `Head`'s lane fails `Live`, every property checked holds. A broken variant's depth is the states of its counterexample. `Rests` holds in every world it is checked in, and there the liveness properties and the invariants at rest agree; on `greatest-replaces` and `accept-alone` `Live` itself was checked as well and fails as `LiveAtRest` does.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/queue/worlds/coord-n3r2 -lncheck final
docker exec -w $PWD oldnet spec/run.sh 2-decisions/queue/broken/greatest-replaces
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`. `-lncheck final` checks liveness once, at the end. The worlds checked at rest alone take minutes; the others seconds.
