# spec/2-decisions/head/

`Head.tla` checks a request's head and the lane it is computed in. The head is what the other nodes go on by: the request itself, its admission, the tokens made of it, and whether it ended. Each node that hears of an admission keeps a copy in its storage, so what the network needs to finish a request is in more than one place and outlives a restart. A lane is where a request is computed, not where it waits for its requester: it is not given to another request while its requester is silent, it is empty once the last token is made, and the answer stays in the heads until the requester comes for it.

## The model

There is no time and no messages, only the order of events. To hear is an act: node `n` joins into its head what another node holds that is up and on the same side of a cut (`Hear`). What is told (the admission, how many tokens, what ended) travels on every datagram; the request itself and the tokens are asked for by name and come (`Taken`, `../../4-exchange/taking/`), so the model joins the whole head at once. To compute is an act too (`Make`): a node on no coordinator's role whose head has the lane's request live makes its next token and records it in its head. How the values a token is made of are not lost is another model's.

- `head[n]`: what node `n` holds in its storage. `adm` is the lane's last admission (a number and a request); `ended[q]` the greatest number of requester `q`'s that `n` knows ended; `tok[r]` the tokens of request `r` that `n` holds; `body` the requests whose request itself `n` holds.
- A request's name is its requester and its number. Names are ordered (by requester, then number), and so are admissions: by number, then by name.
- `role` holds the coordinator's role; `side[n]` the side of a cut `n` is on.
- A requester `q` has one request at a time (`want[q]`, numbered upwards). It says it waits for it (`saying[q]`) until it hears "accepted"; it takes its tokens (`finished[q]`); it tells a coordinator what it ended.

How two copies join (`Join`): the admission of the greater number stands (of the same number, the request of the greater name); the more tokens stand; ended is ended. A word of a requester's request numbered `i` also says its requests below `i` ended, so `Normalize` derives that from any request a head names; a node lets go of the request itself and the tokens of an ended request, and keeps the lane's last admission, whose request it now knows as ended.

| action | what it does |
|---|---|
| `Hear(n, m)` | `n` joins what `m` holds into its head |
| `Make(n)` | `n`, on no role, makes the next token of the lane's request as its head has it |
| `HearWaiting(c, q)` | coordinator `c` hears requester `q` saying it waits for its request: so its requests below it ended |
| `Admit(c, r)` | coordinator `c`, settled (it knows no greater admission and nothing more ended than any node it takes as up), admits `r`, whose requester says it waits for it and which is neither ended nor computed in `c`'s head, into the lane empty in `c`'s head (never admitted, or its request ended, or all its tokens made and in `c`'s head), under a number one greater than any it knows; it writes the head |
| `Accept(c)` | every node `c` takes as up has written the head of `c`'s last admission: `c` tells the requester its request is accepted |
| `TakeOver(n)`, `StepDown(c)` | no coordinator is heard: `n` takes the role; a coordinator hears one of a greater id: it steps down (`../../3-role/succession/`) |
| `Start(q)`, `Resay(q)`, `Finish(q)`, `SayEnded(q, c)` | the requester's: it starts its next request (the one before ends); says it waits again; takes its tokens of a node that is up and holds them all; tells a coordinator what it ended |
| `Stop(n)`, `Restart(n)`, `Wipe(n)`, `Cut(S)`, `Heal` | at most `F` stops, of the nodes in `MORTAL`; a node that stopped starts again with what it recovers of its head (`Recover`: all of it); at most `WP` storages emptied; at most `CUTS` times the nodes of `S` are cut off from the others; a cut heals |

Fairness, the premise of the liveness properties: every act of the network's (`Hear`, `Make`, `HearWaiting`, `Admit`, `Accept`, `TakeOver`, `StepDown`) is weakly fair, a node that stopped starts again (`Restart`), and a cut heals (`Heal`). **Nothing of the requester's is fair**: after "accepted" it may never speak again, and before it, `saying` is a state that lasts, not an act. Faults are bounded, so from some time on there are none, every node is up and every node hears every other.

Not modelled: several lanes (what they share, the shards, the role and the list of who holds what, is other models'); the logs and the KV cache, and how a token is computed (`Keep`, to be written); a requester whose numbers go back (a device restarted or replaced).

## Properties

| property | kind | what it says |
|---|---|---|
| `Live` | liveness | an accepted request is computed to its last token, recorded in a node's storage, or its requester ends it: whether the requester speaks or not |
| `Heard` | liveness | a requester that says it waits is in the end told its request is accepted, or the request is computed |
| `LaneKept` | invariant | one request in the lane at a time: while an accepted request is neither computed nor ended, no node holds an admission of another request above the one it was accepted under |
| `ToldGrows` | action | what a node is told only grows: its lane's admission, and the tokens of a request that did not end (unless its storage is emptied) |
| `EndedStays` | action | an ended request is not brought back to life: a node that knows it ended knows it ever after, across restarts (unless its storage is emptied) |
| `ToldAll` | liveness | that a request ended comes to every node that is up |

## The one place `Live` does not hold

A coordinator counts as "every node" the nodes it takes as up. Two admissions of the same lane can then each be accepted: one by a coordinator that hears only its side of a cut, and one by a coordinator on the other side (`worlds/n3r2-cut-hole`); or one by a coordinator that wrote the head to its own storage and stopped before it told anyone, and one by the node that took the role over while it was down (`worlds/n3r2-restart-hole`). Both get the same number, since neither heard of the other. Once they hear one another the admission of the greater name stands, and the other request is pushed out of the lane: nodes keep its head, and it is admitted again, under a new number, once its requester says again that it waits (`Heard`: `broken/pushed-out-never-again`). If its requester is silent, it stays where it is, and `Live` fails. `LaneKept` fails in the same worlds, as soon as the second admission is written while the first, accepted, is unfinished (checked once alone; the worlds' configurations leave it out).

The protocol leaves this as it is. To keep it, an admission would have to say which request it follows, so that a node could tell a request pushed out from one that ended and was never heard of; telling them apart wrongly would bring an ended request back to life. With a single requester, whose names grow with its numbers and whose later request says the earlier ended, a request pushed out has always ended (`worlds/n2r1q2-restarts`).

## Worlds

| world | what it is | checks |
|---|---|---|
| `n3r2` | 3 nodes, 2 requesters with one request each, one token a request; no fault | all |
| `n3r2-stops` | as `n3r2`; one of the two nodes off the role stops and starts again, the coordinator does not | all |
| `n3r2-restart` | as `n3r2`; any one node stops and starts again, the coordinator too | all but `Live`, `LaneKept` |
| `n3r2-restart-hole` | the same world | `Live`: fails |
| `n3r2-cut` | as `n3r2`; the nodes are parted once into two sides, each with its coordinator, and joined again | all but `Live`, `LaneKept` |
| `n3r2-cut-hole` | the same world | `Live`: fails |
| `n2r1q2-restarts` | 2 nodes, 1 requester with two requests one after the other; both nodes stop and start again | all |
| `n2r1-wipe` | 2 nodes, 1 requester; one storage emptied | all but `ToldAll` (the one node told that a request ended may be the one emptied) |

## Broken variants

In `broken/HeadBroken.tla` (which extends `Head`), swapped in by a configuration in `broken/` named for it:

| configuration | on | swapped in | result |
|---|---|---|---|
| `yield-to-silent` | `n3r2` | `Free <- FreeOrSilent`: the lane is given to another request once the requester of the one in it is silent | `Live` violated: a request is accepted and its requester falls silent; the coordinator admits the other requester's request into the lane, and the first is never computed |
| `number-not-raised` | `n3r2` | `Number <- NumberNotRaised`: an admission takes the greatest number the coordinator knows, not one greater | `Heard` violated: the second request is admitted under the number of the first, which was computed and is of the greater name; the nodes keep the first, the coordinator hears it back, finds the lane empty and admits the second again, for ever |
| `accept-at-once` | `n2r1-wipe` | `AllWrote <- AllWroteSelf`: the coordinator says "accepted" once it has written the head itself | `Live` violated: the coordinator says "accepted", and its storage is emptied before any other node heard of the admission |
| `head-in-memory` | `n2r1q2-restarts` | `Recover <- RecoverNone`: the head is in memory alone | `Live` violated: an accepted request, both nodes stop and start again, and none of them knows of it |
| `join-overwrites` | `n3r2` | `Join <- JoinOverwrites`: a node that hears another takes what that one was told in the place of its own | `ToldGrows` violated: a node that knows of the admission hears one that does not, and its admission goes back to none |
| `ended-in-memory` | `n2r1q2-restarts` | `Recover <- RecoverEndedNot`: that a request ended is in memory alone | `EndedStays` violated: the coordinator is told a request ended, stops and starts again, and the request is live in its head once more |
| `ended-told-coordinator-only` | `n3r2` | `JoinEnded <- JoinEndedNot`: that a request ended stays with the coordinator the requester told it | `ToldAll` violated: the other nodes never learn it |
| `pushed-out-never-again` | `n3r2-cut` | `Admissible <- AdmissibleFresh`: a request the coordinator already holds a head of is taken as an old one, and not admitted again | `Heard` violated: a request admitted on one side of a cut is pushed out of the lane once the sides join; its requester goes on saying it waits, and it is never admitted again |

One half of a rule has no variant: that the nodes keep the head and the log of a request pushed out of the lane. There is no log here; a node that let the head go would have the request again of its requester when it says again, and compute it from the start. That is slower and changes no property.

## Results

TLC, breadth first, 4 workers on a machine busy with other work, liveness checked once at the end. Each world is checked whole; the worlds have no violation but the two `-hole` ones, which fail `Live` as said above; each broken variant fails the property its configuration names.

| configuration | distinct states | depth | time | result |
|---|---:|---:|---:|---|
| `n3r2` | 2,252 | 20 | 2 s | no violation |
| `n3r2-stops` | 11,808 | 21 | 10 s | no violation |
| `n3r2-restart` | 62,732 | 24 | 42 s | no violation |
| `n3r2-restart-hole` | 62,732 | 24 | 20 s | `Live` violated, 19 states: coordinator 2 admits a request of requester 1 and stops before it tells anyone; node 0 takes the role and admits requester 0's request under the same number, which is accepted; node 2 starts again, and requester 1's request, of the greater name, takes the lane |
| `n3r2-cut` | 223,405 | 26 | 2 min 47 s | no violation |
| `n3r2-cut-hole` | 223,405 | 26 | 1 min 31 s | `Live` violated, 17 states: node 2, cut off alone with the role, admits and accepts requester 0's request; on the other side node 0 takes the role and admits requester 1's under the same number; once they join, requester 1's takes the lane |
| `n2r1q2-restarts` | 4,274 | 20 | 1 s | no violation |
| `n2r1-wipe` | 68 | 10 | under 1 s | no violation |
| `yield-to-silent` (broken) | 14,606 | 20 | 7 s | `Live` violated |
| `number-not-raised` (broken) | 2,544 | 15, back to 14 | 2 s | `Heard` violated |
| `accept-at-once` (broken) | 72 | 6 | under 1 s | `Live` violated |
| `head-in-memory` (broken) | 3,630 | 16 | 1 s | `Live` violated |
| `join-overwrites` (broken) | 12 | 5 | under 1 s | `ToldGrows` violated |
| `ended-in-memory` (broken) | 161 | 6 | under 1 s | `EndedStays` violated |
| `ended-told-coordinator-only` (broken) | 1,848 | 15 | 1 s | `ToldAll` violated |
| `pushed-out-never-again` (broken) | 220,740 | 17 | 1 min 18 s | `Heard` violated |

A broken variant's depth is the states of its counterexample.

## Running

```
docker exec -w $PWD oldnet spec/run.sh 2-decisions/head/worlds/n3r2 -lncheck final
docker exec -w $PWD oldnet spec/run.sh 2-decisions/head/broken/yield-to-silent
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`. `-lncheck final` checks liveness once, at the end.
