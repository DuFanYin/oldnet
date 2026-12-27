# spec/2-decisions/whole/

`Whole.tla` puts back, small, what `../keep/Keep.tla` takes as given, to see whether the rules that hold apart hold together: what a node says it holds apart from what it holds, whom a node asks found in a roster that may be old (`../../4-exchange/roster/`), a node that takes a value of another only if that one says it holds it and gives it (`../../4-exchange/taking/`), and a network that cuts a node off. It asks three things that none of the models alone can:

1. **A node that says it holds a value it does not hold.** In `Keep` to say and to hold are one; in `Taking` the asker moves on from a node that gives nothing, so nothing there tells whether a value nobody truly holds, while somebody says he does, is made again.
2. **Rules that wait for each other**: filling a log, leaving a shard, going to one with no node; whether a rule whose wrong guess only costs time in one place makes another wait for good.
3. **Two sources for two uses**: the roster says whom to ask, and only an answer is taken as fact. Whether a roster that is old, lacks a node or says too much makes a node do what it need not (a cost), or never do what it must (a stall).

It is in the decisions layer: it is about what is computed and kept and who is on which shard, as `Keep` is. It takes `Truth` and `Absent` as given (a record is its node's, and current), and `Taken` in the form that an ask that brings nothing is no step (the asker asks another, or the same one again; `Taking` checks that it moves on). `Listed` it does not take: the roster is in the model, small. The request's head and its lane (`../head/`) are not here: see "Not modelled".

## The model

One request, `G` stages of `P` shards each, `N` nodes, `T` steps, the first `PR` the prompt's, as in `Keep`. The variables and actions of `Keep` are here (`in` is a Boolean), with these changes and additions:

| variable | what it is |
|---|---|
| `ros[m][n]` | `n`'s entry in `m`'s roster, as `m` last heard it from `n`: the shard `n` is on, and the stages whose log it keeps away from its place. At the start, the layout. A node starts again with the layout alone; the entry of a node that stopped stays as it was last heard |
| `iso` | the node cut off from the rest, `{}` for none |
| `hw`, `tk` | read by broken variants alone: how far a node's log of a stage ever came since its storage was last emptied; the last token any node made (what the head tells) |
| `gaveup` | read by a broken variant alone: what a node asks no more of whom |

What a node says of its log of a stage is `Rec(n, g)`, read off the log (how far it is whole). Where a value comes from is where `Keep` and this model part: in `Keep` any up node gives what is in its storage; here node `m` gives `n` a value of its log of stage `g` only if `m` is up, within `n`'s reach, among `n`'s candidates for `g` (the layout's nodes of the stage, and those `n`'s roster says are on it or keep its log), says it holds the value, and does hold it (`Gives`). A part of a handoff, an input a node of the stage has in hand, the request itself, come the same way, of a node within reach. An ask that brings nothing is no step: so a node that says what it does not hold takes only the asker's time, unless a rule waits for what is said.

| action | what changes from `Keep` |
|---|---|
| `FillLog(n)`, `TakeInput(n)`, `Finish(n)` | the value of a node that `Gives` it; `TakeInput` as long as `MayDo(n)` (a rule: always) |
| `Hear(n, m)` | `m` is found by the layout or `n`'s roster, and within reach; only while `n` may find itself paired with a shard (`MayBePaired`): its roster has one with no node, or it may still take one so wrongly |
| `Fill(n, q)` | `n` goes to a shard its roster has no node on that is up, as far as `n` hears (`Occupied`, a rule). That a node that stopped or is cut off is taken as absent is given (`Absent`, `../../5-evidence/hearsay/`). A roster that is old may send it to a shard that has a node: a move in vain |
| `Learn(m, n)` | `m` hears `n`'s roster entry as `n` says it now |
| `Cut(n)`, `Heal` | `n` is cut off from the rest (at most `CUTS` times); the cut heals. `Heal` is the network's premise and counted with the protocol's acts: a world where a cut stays is not one the protocol is said to finish in |
| `Miss(m, n, g, t)` | `m` asks `n`, a candidate that says it holds step `t` of stage `g`, and nothing comes (at most `LOSSES`). By the rule (`GiveUp`) it changes nothing: `m` asks again in turn |
| `Unread(n, g, t)` | step `t` of `n`'s log of stage `g` can be read no more while the process runs (at most `UNREAD`; the storage's fault, a read that fails). By the rule (`Unreadable`) `n` takes its storage as emptied and starts again, as after a wipe: what it held is gone whole, so it holds no step any asker might wait on it alone for, and it says so |

| `TurnAside(n)` | `n` turns to a request before this one in its queue (`../queue/`) and is back at this one: it let go of its KV cache of it (at most `ASIDE` times; no fault). When it goes on is when it next acts |

The rules a broken variant swaps out are operators of their own: `Rec`, `MayDo`, `MayFill`, `GiveUp`, `Lower`, `Occupied`, `AwayListed`, `KeptLeaving`, `KeptAside`, `Unreadable`.

## Properties

| property | kind | what it says |
|---|---|---|
| `NoStall` | invariant | while the world is feasible and the request not done, something can be done (a cut heals: `Heal` is one of the things) |
| `Onward` | action | with no fault, no cut, no misjudged or lost thing and no move in vain (those come to an end: `MovesEnd`, `../filling/`), each step raises a bounded rank (`Keep`'s, and `N` for each roster entry that is as its node says it). With `NoStall`: once the faults are spent and the network is whole, the request is done. **`NoStall` and `Onward` together are `Live`** |
| `SaysHas` | invariant | what an up node says of its log it holds: it gives every step it says |
| `Kept` | invariant | a node that passed a step holds it |
| `NoneEmptied`, `NoneEmptiedEver`, `NoneTakenBack` | action | as in `Keep` |

Thrift that only costs time (a step done by a node while another holds it; an ask that brings nothing) is not a property here, and not counted: every node of a shard computes every step by design, so counting a step done twice measures nothing of the rules, and an ask that brings nothing is no step in this model.

## What it finds

**A node that says it holds a value it does not hold stalls nothing by itself.** With the record saying how far the log ever came, not lowered by a restart that loses the last, unwritten steps (`Rec <- RecHigh`), `SaysHas` is violated at once, and `NoStall`, `Kept` and `Onward` hold in the worlds tried (see "Rules with no variant caught here"), with the very same distinct states as the model's own: no rule reads a record but to choose whom to ask, and a value is taken only of a node that holds it. A step nobody holds is made by the nodes that have not passed it (a node that has passed it holds it: `Kept`), whoever says what; a node that says more of its own log than it holds is behind, and does the step itself.

It stalls the request once a rule waits for what is said. Let a node do a step only if no node it may ask says it holds it, and take it otherwise (`MayDo <- MayDoIfNoneSays`): with true records that holds too (one who says, holds, and gives), and with records that say more it stalls in 12 states: both nodes of a stage hold step 0 and restart with it unwritten; each comes back saying that it holds it, and waits to take it of the other. So that a node says only what it can read out is needed exactly where some rule defers to what is said; the rules here defer nowhere.

**A wrong guess that only costs time in one rule becomes a stall in another** where a rule reads it as a fact: an ask that brought nothing read as "it has it no more" (`gives-up`); a token the head tells was made read as "do not make it again" (`waits-when-told`); the roster read as the answer "a node is on that shard" (`roster-as-answer`, the entry of a node that stopped stays in every roster). With the rules as they are, none of them waits for another: filling a log waits for nothing, leaving waits for the answer of a node that is there to give it and nothing else, going to a shard with no node waits for no one's word that it may.

**A step of a log that cannot be read, the process running on, stalls the request.** Take the step out of the log and run on (`Unreadable <- UnreadableRunsOn`): the node's KV cache is past the hole, so neither replay (a KV cache behind the log), nor the ordinary step (a KV cache at the log's head), nor filling the log (another that holds the step) brings it back; and its record says nothing from the hole on. Where it alone held the step, whoever needs it waits for good (`runs-on-with-a-hole`, 4 states: stage 0's one node does step 0, cannot read it, and stage 1 waits). With the rule, a read that fails is a wipe: the node starts again with nothing, and a step nobody holds is made again by the nodes that have not passed it, as after any wipe.

**The roster that is old, lacks or says too much only costs time** while it is read for whom to ask alone: entries left behind by moves, a stop, a restart, a wipe and a cut, in every world checked whole. A roster that says nothing of the logs a node keeps away from its place only costs time too (`AwayNotListed`, below).

**That a log is the request's and the stage's, not the shard's nor the lane's, is thrift.** A node that leaves its shard, or turns to a request before this one, keeps its log and goes on giving it. Break either half alone and nothing fails: the log that goes was of a node whose KV cache goes with it, and a step nobody holds is done as an ordinary step (`MayDo`). It is that rule that stands in. Break it too, so that a token the head tells was made is taken and not made again (`MayDoIfNotTold`), and the request stalls, with no fault at all (`log-by-shard`, `log-by-lane`); so it does when the log is kept and the roster does not say where (`away-not-listed`). In the same worlds `MayDoIfNotTold` alone stalls nothing, as no value is ever lost there: so in each pair both halves are at work. What the rule saves is time: the steps that would be done again.

## Worlds

TLC, breadth first, 4 workers on 2 cores of a busy machine, at most 10 minutes each. Every world checks `Kept`, `SaysHas`, `NoStall`, `NoneEmptied`, `NoneTakenBack` and `Onward`; no violation in any.

| world | what it is | distinct states | depth | time |
|---|---|---:|---:|---:|
| `g1n2-restarts` | 1 stage of 1 shard, 2 nodes, 2 steps; two restarts | 1,391 | 17 | 1 s |
| `g2n2-fault` | 2 stages of 1 shard, 2 nodes, 3 steps; a restart or a wipe, a cut, a lost ask | 2,672 | 24 | 2 s |
| `g2n3-quiet` | 2 stages, 3 nodes, 3 steps; one misjudged move | 10,202 | 30 | 4 s |
| `g2n3-cut` | 2 stages, 3 nodes, 3 steps; one cut, healed | 13,446 | 32 | 5 s |
| `g2n3-moves` | 2 stages, 3 nodes, 2 steps; two misjudged moves | 14,867 | 27 | 8 s |
| `g2n3-fault` | 2 stages, 3 nodes, 2 steps; a stop, a restart or a wipe | 25,746 | 27 | 7 s |
| `g1p2n3-fault` | 1 stage of 2 shards, 3 nodes, 2 steps; a stop, a restart or a wipe | 24,638 | 26 | 7 s |
| `g2n3-cut-fault` | 2 stages, 3 nodes, 2 steps; a cut and a fault | 444,464 | 36 | 1 min 12 s |
| `g2n3-faults` | 2 stages, 3 nodes, 2 steps; two faults | 576,773 | 39 | 1 min 51 s |
| `g2p2n5-stop` | 2 stages of 2 shards (a handoff), 5 nodes, 2 steps of prompt; a stop | 77,347 | 32 | 48 s |
| `g2p2n4-restart` | 2 stages of 2 shards, one node a shard: 4 nodes, 2 steps of prompt; a restart | 3,168 | 23 | 3 s |
| `g2p2n4-wipe` | the same with a wipe alone | 2,083 | 24 | 3 s |
| `g2n2-unread` | 2 stages of 1 shard, 2 nodes, 2 steps; a step of a log can be read no more, once | 63 | 15 | 1 s |
| `g2n3-unread` | the same with 3 nodes | 8,526 | 27 | 5 s |
| `g2n3-aside` | 2 stages, 3 nodes, 2 steps; no fault; twice a node turns to a request before this one, and back | 1,028 | 17 | 1 s |

## Broken variants

In `broken/WholeBroken.tla`, swapped in by a configuration in `broken/` named for it; each is caught.

| configuration | swapped in | on | result |
|---|---|---|---|
| `says-more` | `Rec <- RecHigh`: the record says how far the log ever came, a restart that loses unwritten steps does not lower it | `g1n2-restarts` | `SaysHas` violated, 5 states: node 0 does step 0, restarts with it unwritten, comes back saying it |
| `says-more-waits` | `RecHigh`, and `MayDo <- MayDoIfNoneSays`: a node does a step only if no node it may ask says it holds it | `g1n2-restarts` | `NoStall` violated, 12 states, as told above |
| `waits-when-told` | `MayDo <- MayDoIfNotTold`: a token the head tells was made is taken, not made | 1 stage, 2 nodes, 3 steps, one restart | `NoStall` violated, 5 states: node 0 makes token 0 and restarts with it unwritten; nobody holds it, the head tells it was made, nobody makes it |
| `gives-up` | `GiveUp <- GiveUpForGood`: an ask that brought nothing is not made again | 2 stages, 2 nodes, 2 steps, one lost ask | `NoStall` violated, 4 states: node 0 does step 0 of stage 0; node 1 asks it for that input, the datagram is lost, node 1 never asks again, and node 0 is stage 0's only node |
| `any-word` | `Lower <- LowerAny`: a node leaves on the answer of any node of its shard | 2 stages, 3 nodes, no step, two misjudged moves | `NoneEmptied` violated, 5 states: two nodes of a shard hear each other and both leave |
| `roster-as-answer` | `Occupied <- OccupiedByRoster`: a node takes a shard as having a node if its roster has one there, up or not | 2 stages, 3 nodes, 3 steps, one stop | `NoStall` violated, 7 states: stage 1's one node stops; its entry stays in every roster, the spare node of stage 0 does not go, and stage 0 waits for token 0 |
| `runs-on-with-a-hole` | `Unreadable <- UnreadableRunsOn`: a node that cannot read a step of its log takes it out of its log and runs on | `g2n2-unread` | `NoStall` violated, 4 states: stage 0's one node does step 0, cannot read it back; stage 1 waits for that input for good |
| `log-by-shard` | `KeptLeaving <- KeptLeavingNone`, and `MayDo <- MayDoIfNotTold`: a node that leaves its shard lets go of its log of the stage, and a token told made is taken, not made again | 2 stages, 4 nodes, 2 steps, one misjudged move | `NoStall` violated, 18 states: node 3 makes token 0 on the last stage and leaves, its log gone; node 1, which stays there, was told token 0 was made, and waits for it |
| `log-by-lane` | `KeptAside <- KeptAsideNone`, and the same: a node that turns to a request before this one lets go of its log of this one | 1 stage, 2 nodes, 2 steps, no fault, one turn aside | `NoStall` violated, 6 states: the same, of a node that turns aside |
| `away-not-listed` | `AwayListed <- AwayNotListed`, and the same: the roster says nothing of the logs a node keeps away from its place | `g2n3-moves` | `NoStall` violated, 21 states: a node makes a token on the last stage and moves away; its log holds it, and the one node of the last stage does not know whom to ask |

### Rules with no variant caught here

Tried and not caught: no violation of what the world checks (the configurations are not in the repository).

| rule | variant | world (distinct states) |
|---|---|---|
| a node says only what it can read out (as a rule of `Live`) | `Rec <- RecHigh`, checking `NoStall`, `Kept`, `Onward` | `g1n2-restarts` (1,391); the same with 3 steps (4,695); 2 stages, 3 nodes, 2 steps, two restarts (492,314) |
| a node does the next step without asking who holds it | `MayDo <- MayDoIfNoneSays`, records true | `g1n2-restarts` (1,322) |
| a log is the request's and the stage's: kept on leaving the shard | `KeptLeaving <- KeptLeavingNone` | the world of `log-by-shard` (122,424); `g2n3-moves` (11,918); `g2p2n5-stop`, a handoff (69,731) |
| the same, kept on turning to a request before this one | `KeptAside <- KeptAsideNone` | the world of `log-by-lane` (262); `g2n3-aside` (2,775) |
| the roster says which stages' logs a node keeps away from its place | `AwayListed <- AwayNotListed` | `g2n3-moves` (14,867) |
| a node does the next step whatever it was told was made (where no value is lost) | `MayDo <- MayDoIfNotTold` | the worlds of `log-by-shard` (127,156) and `log-by-lane` (133); `g2n3-moves` (14,139); with a fault it is caught (`waits-when-told`) |
| a node fills its log at any time | `MayFill <- MayFillReplayed`: only once it has replayed its own | `g2n3-fault` (19,376): the steps it may not fill yet come to it, once it has replayed, as the sum another holds |

`SaysHas` is caught by `says-more`, but it says the rule again; what the rule is for shows only with a rule that defers to what is said (`says-more-waits`).

## Not modelled

- The request's head and its lane (`../queue/`): admission, a request waiting its turn, the requester. The one count of it here, the tokens told made, is read by a broken variant only. How the head and the decisions meet is the next model's.
- Which of several nodes goes to which of several shards with none (`../filling/`).
- Records heard late: a node's record is its current one. An older one only makes an ask bring nothing, which is no step here; it would matter to a rule that defers to what is said, which none does.
- How an asker moves on from a node that gives nothing (`Taking`), and the roster's datagrams (`Roster`): here a node learns an entry of its node directly, as `Listed` says it comes to.
- Weights in the roster (`../storage/`): a node pulls its shard's weights of any node within reach that stores them.

## Running

```
TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/whole/worlds/g2n3-fault
TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/whole/broken/says-more-waits
```

inside the container, from the repository's root (`run.sh` takes an 8 GB heap).
