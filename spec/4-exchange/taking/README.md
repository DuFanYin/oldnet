# spec/4-exchange/taking/

`Taking.tla` checks how a node takes a value of another, by datagrams. The models of the decisions (`../../2-decisions/`) have no datagrams: there a step is enabled once an up node holds its input. This module checks what that takes for granted, for one value and one node that lacks it (the asker).

## The model

- The nodes that may hold the value: each runs or has stopped, and holds the value or not. `HOME` are those the layout names for the value, the asker's candidates from the start: the nodes of the shard that makes it and of the shards that use it (a node comes to hold a value by making it, or by taking it for its own step).
- A node's entry of the roster is what the node said last: whether it holds the value. No datagram is modelled for it (`../roster/`): a node says the truth as it is, and the latest stands (a datagram's stamp orders them), so its entry is the node's state at some time before. One that stopped is taken as absent, and one that is up may be by mistake. The asker comes to hear so which nodes off the layout hold the value: a node moved to another shard keeps what it made.
- Between the asker and a node, the asks and the answers are datagrams. A path may be cut, both ways (the asker takes a node as answering by the echo of its own datagrams); on a path that is not cut, a bounded number are lost.
- The value is of `PIECES` pieces. A node answers by what it holds, not by what its record says (a record may say less: what a node took of another is not in it), and one of three: it lacks the value (`"lacks"`); it holds it, and so much is queued on its uplink before it (`"queued"`, with the count); it holds it and is sending it (`"holds"`, a piece with the answer). Whoever gives a piece, it is the value's.
- What is queued before the value (`ahead[x]`, at most `Q`) is what the node gives others first: it goes down as the node's uplink sends it (`Serve`, fair), and nothing is queued anew before the value, for who asks later queues behind it.
- A node may withhold the value (`Withhold`, at most `WH` nodes): it is up, it answers, it holds the value and says so, as its record does, and it gives nothing of it, for good. It never sends, or the pieces it sends never get through while its answers do; to the asker the two are one. Its queue goes down no more: it answers `"queued"` with the same count, or, with nothing queued, `"stale"` (it says it is sending, and nothing comes).
- **An uplink sends by classes** (`HIGH > 0`): what a step waits for goes first, a snapshot's or a shard's weights only when none of that waits, and within a class in the order asked. Of a value of a lower class, things of a higher class (`hi[x]`) come to be queued before it at any time (`ArriveHigh`) and are sent first (`ServeHigh`, fair); what is queued before it of its own class (`ahead[x]`) is sent only when none of the higher class waits. A node's answer says both counts; the asker's rule reads the count of the value's own class alone, which only goes down. `HIGH = 0` is a value of the highest class, which nothing comes before anew: the model as it was before the classes.
- **The bound on the higher class** (`HighBound`): at most `HIGH` come in all (`RENEW = FALSE`), or at most `HIGH` between two things of the value's class a node sends, for ever (`RENEW = TRUE`: a step's values are so many, and a step's are sent in less than a step's time). A node that withholds the value, which sends nothing of its class, goes on sending the higher class for ever. With no bound, nothing of a lower class need ever be sent (`broken/higher-without-bound`).
- **The device's premise** (`AsksWait`): the asker asks a node again for a value no sooner than the node's uplink sends one thing of the value's class, what is of a higher class sent first: for a value of the highest class, the time between two asks is longer than a datagram's on the uplink; for one of a lower class, longer than that and what the higher class takes of the uplink meanwhile. So between two answers of a node that sends, its queue of the value's class went down or a piece came. No rule makes this; the protocol's rule for moving on stands on it (`broken/asks-faster-than-the-uplink`, `broken/asks-faster-than-the-class`).

The asker's rule is the protocol's core, with no optimization. The search in turn is `Search.tla`'s (`common/`), which `Turns` and `Awaiting` take too; how many turns a candidate was passed over is counted from the asker's last ask of it, whatever answers come meanwhile (`../turns` says why):

| action | what it does |
|---|---|
| `Ask(x)` | of the candidates, a node that answers, said it holds the value and is not still is asked, and the one asked last as long as it is such a one; with none, the next candidate in turn (`InTurn`: all of them, a node that said it lacks the value too: that answer holds for its turn alone), one that does not answer passed over at most `SKIPS` turns running |
| `Unanswered(x)` | an answer's time goes by with none: `x` is taken as not answering (it may yet answer) |
| `AskArrives(x)`, `AnswerArrives(x)` | the ask comes to `x`, which answers (`Answer`, `Sent`); its answer comes to the asker. A node whose answer says it holds the value, after an answer that said it holds it too, with no piece between and no less said queued before the value of the value's class (`Onward`), is **still**: the asker moves it to the end of the turn (it is no giver, and the turn asks it again only when it comes round to it). A node whose count goes down is stayed with: it is asked on |
| `Serve(x)` | `x`'s uplink sends one thing of the value's class queued before the value, to another, once nothing of a higher class waits |
| `ServeHigh(x)`, `ArriveHigh(x)` | `x`'s uplink sends one thing of a higher class; one comes to be queued, within `HighBound` |
| `Says(x)`, `TakenAbsent(x)`, `Tell` | `x`'s entry is as `x` is now; one that stopped is taken as absent; the asker's roster comes to say who holds the value off the layout |

The world's acts: `Stop(x)` (at most `F`), `Cut(x)` (at most `CUTS`) and `Heal(x)`, `Turn(x)` (a node comes to hold the value or lets it go, at most `TURNS`), `AskLost`, `AnswerLost` (at most `LOSSES`), `Misjudged(x)` (at most `MIS`), `Withhold(x)` (at most `WH`). The protocol's acts, a datagram's arrival and `Heal` are weakly fair: **a cut heals**. That is the one place that says datagrams between two nodes that are up get through in the end, and the protocol is not said to finish in a world where a path between two of them stays cut. The model stops once the asker has the value.

## Properties

| property | what it says |
|---|---|
| `Taken` | a value that an up node within reach goes on holding, and gives, is taken, whatever a node that withholds it says: the asker holds to no node |
| `NoNeedlessMove` | the asker never moves to the end of the turn a node that would give it the value (up, within reach, holding it and not withholding it): one whose queue goes down, or that sends it, is asked on. It is the asks counted: moving on from such a node is what costs, for the next candidates are asked, each queues the ask too, and the value may come of several at once. A ghost, `needless`, is set at such a move |

## Results

TLC with 16 workers; every world checks `TypeOK` and `Taken`, and none is violated. The worlds with three nodes have two of them on the layout, a value of two pieces and `SKIPS = 1`; each bounds the faults of one kind, since all of them at once do not finish (stopped at 24 million distinct states, nothing violated by then).

| world | the faults | distinct states | time |
|---|---|---|---|
| `worlds/n2` | two nodes, one on the layout: a stop, a cut, a loss, a turn and a misjudgment, one each | 1,539,304 | 1 min 40 s |
| `worlds/n3-stops` | a stop and a turn | 5,209,877 | 8 min 51 s |
| `worlds/n3-cuts` | a cut and a loss | 942,103 | 1 min 34 s |
| `worlds/n3-misjudged` | a misjudgment and a turn | 11,208,645 | 17 min 45 s |
| `worlds/n3-withholds` | a node that withholds the value, and a loss; checks `TypeOK` and `Taken` | 2,005,516 | 3 min 27 s (4 workers) |
| `worlds/n2-queued` | two nodes, both on the layout; up to two things queued before the value on a node's uplink, and a loss; checks `NoNeedlessMove` too | 108,050 | 15 s |
| `worlds/n2-queued-withholds` | the same with a node that withholds the value and no loss; checks `TypeOK`, `NoNeedlessMove` and `Taken` | 141,632 | 8 s |
| `worlds/n3-queued` | `n2-queued` with three nodes, two on the layout | not whole: 3,044,216 when stopped after 5 min, no violation by then | |
| `worlds/n2-classes` | two nodes, both on the layout; the value of a lower class, one thing of its class queued before it at most, one of a higher class coming before it once in all; checks `NoNeedlessMove` and `Taken` | 79,963 | 12 s |
| `worlds/n2-classes-withholds` | the same with a node that withholds the value; checks `TypeOK`, `NoNeedlessMove` and `Taken` | 484,869 | 23 s |
| `worlds/n2-classes-renew-withholds` | the same with the higher class for ever (`RENEW`: one between two things of the value's class a node sends, and for ever at the node that withholds the value) | 4,014,332 | 3 min 21 s |

The worlds with something queued (`Q > 0`) are the smallest that have what the queue is about: a node that gives with something before the value, and another the asker might move on to. The worlds above them have `Q = 0`: nothing queued, so the answer "queued" never comes and the model is the one it was before the queue was added: `n2`, checked whole again on 16 workers, found the very same 1,539,304 distinct states, with no violation (8 min 1 s on a busy machine). The others were not run again.

With the classes added (`HIGH = 0` in the worlds above), `n2-queued` was checked again whole and found the very same 108,050 distinct states, with no violation: with `HIGH = 0` nothing of the classes moves, and what the premise reads of them is the same as before.

With `Withhold` and the still candidate added (`WH = 0` in the worlds above), `n2` and `n3-cuts` were checked again whole on 4 workers and found the very same distinct states, with no violation; `n3-stops` and `n3-misjudged` were run for 10 minutes each, before the change and after it, with no violation by then (about 3 million distinct states each); each broken variant but `says-more-than-held` fails as before, with the same distinct states.

Each broken variant, in `broken/TakingBroken.tla` (which extends `Taking`), swapped in by a configuration in `broken/` named for it, fails the property its configuration names. The variants take one constant more, `MAKERS`: those of `HOME` on the shard that makes the value (the others are on a shard that uses it).

| configuration | swapped in | result |
|---|---|---|
| `told-of-none` | `Tell <- TellNone`: the asker's roster says nothing of the nodes off the layout | `Taken` violated: the one node that holds the value is off the layout and is never asked |
| `stays-with-the-silent` | `Givers <- GiversThoughQuiet`: the asker stays with the node that said it holds the value, whether it answers or not | `Taken` violated: that node gives a piece and stops, and the asker never asks the other node that holds the value |
| `stays-with-the-claimant` | `Givers <- GiversThoughStill`, on `n3-withholds`: the asker stays with the node that said it holds the value while it answers, whether it gives anything or not | `Taken` violated: the asker took a piece of the node off the layout, then asks the node that withholds the value, and stays with it for good; the other is never asked again. The twin of `stays-with-the-silent` |
| `candidates-of-makers` | `Candidates <- CandidatesOfMakers`: of the layout's nodes the asker asks only those of the shard that makes the value | `Taken` violated: the one node that holds the value is of a shard that uses it, and is never asked |
| `answers-by-record` | `Answer <- AnswerByRecord`: a node answers by its record, which tells what it made, not what it took of another | `Taken` violated: the node that holds the value took it, says it lacks it, and gives nothing |
| `passed-over-for-good` | `TurnNext <- TurnNextForGood`, `TurnCounted <- TurnCountedNot`: a candidate that does not answer is passed over with no bound | `Taken` violated: one datagram lost, and the node that holds the value is never asked again |
| `no-queued-answer` | `Sent <- SentNoQueue`, on `n3-queued` with no loss: a node answers that it lacks the value or holds it, and one that holds it with something queued before it says it holds it and gives nothing | `NoNeedlessMove` violated, 8 states: node 0 has two things queued before the value, answers "holds" with nothing, sends one, answers so again, and is moved to the end of the turn, though it would give the value next. `Taken` is not what fails: the turn comes round to it. It is the asks: every candidate asked again for each node so passed |
| `lacks-for-good` | `InTurn <- InTurnLacksForGood`, two nodes, one turn of holding: a node that answered that it lacks the value is passed over by every turn after | `Taken` violated, 11 states: node 0 answers that it lacks the value, and comes to hold it while the answer is on its way; node 1 lacks it too; both said so, and nobody is asked again |
| `stays-with-the-queued` | `Givers <- GiversThoughStill`, on `n2-queued-withholds`: the asker stays with the node that said it holds the value while it answers, whether its count goes down or anything comes or not | `Taken` violated, a loop back to state 8 of 10: node 0 withholds the value, says it is sending it and nothing comes, and the asker stays with it; node 1, which holds the value too, is never asked. (A node that withholds it with something queued says the same count for good, and is passed so too) |
| `later-first` | `Serve <- ServeLaterFirst`, on `n2-queued` with no loss: a node's uplink lets one that asks later before the value | `Taken` violated: the count before the value never comes to nothing, and the asker never gets the value. Who asks later queues behind: the rule that makes the count mean anything |
| `asks-faster-than-the-uplink` | `AsksWait <- AsksWaitNot`, as `no-queued-answer`: not a rule but the device's premise broken, the asker asking a node again sooner than its uplink sends anything | `NoNeedlessMove` violated, 7 states: two answers of node 0 say the same count, and node 0 is moved to the end of the turn. The rule for moving on stands on the premise |
| `counts-every-class` | `Onward <- OnwardEveryClass`, on `n2-classes`: the count that keeps a node asked on is all that is queued before the value, of every class (the rule as it read before the classes) | `NoNeedlessMove` violated, 9 states: node 0 says one thing of the value's class is queued before it and none of a higher; it sends that one, one of a higher class comes, and it says none of the value's class and one of a higher: no less in all, and it is moved to the end of the turn, though it would give the value next |
| `moves-on-the-first-class-only` | `Onward <- OnwardFirstClassOnly`, on `n2-classes-withholds`: the asker moves on only from a node that holds a value of the highest class, and stays with one that says it holds a value of a lower class | `Taken` violated, a loop: node 0 withholds the value and says it is sending it, nothing comes, and the asker stays with it; node 1, which holds it too, is never asked. Moving on is no rule of the highest class alone |
| `moves-by-sends` | `Onward <- OnwardBySends`, `AsksWait <- AsksWaitAnyClass`, on `n2-classes-renew-withholds`: the asker stays with a node whose uplink sent anything since its answer before, of any class, and asks again as soon as it did | `Taken` violated, a loop: node 0 withholds the value and goes on sending the higher class, so each of its answers says its uplink sent something, and the asker stays with it; node 1 is never asked. Where the higher class comes once in all (the same swap on `n2-classes-withholds`, not kept as a configuration) it holds: 495,432 distinct states, `NoNeedlessMove` and `Taken`. What a node sends of a class other than the value's tells nothing of the value: the count of the value's own class does |
| `asks-faster-than-the-class` | `AsksWait <- AsksWaitAnyClass`, on `n2-classes`: not a rule but the premise broken, the asker asking a node again for a value of a lower class as soon as its uplink sent anything, of the higher class too | `NoNeedlessMove` violated: node 0 is asked again after its uplink sent the higher class and before it sent of the value's class, says the same count, and is moved. The rule stands on this premise too |
| `higher-without-bound` | `HighBound <- HighBoundNot`, on `n2-classes` with no node that withholds the value: not a rule but the premise broken, the higher class with no bound | `Taken` violated, with no node that withholds the value: the higher class comes before the value at both nodes for ever, and neither sends it. No rule of the asker's makes up for it: the bound is the premise every rule here stands on |

A node that says it holds the value when it does not is no variant here: to the asker it is one with a node that holds the value and withholds it (`n3-withholds`), and the asker passes both alike. That a node says it holds only what it can read out is a rule of the decisions: a value nobody holds must not be taken as held, or it is never made again. It stands in `../../2-decisions/keep/`, whose variant lets a value go before it is written.

One of the asker's choices is no rule of these properties: among the nodes that said they hold the value, the one asked last first. With any of them in its place `Taken` holds. It is there for what it spares (a value comes of one node, not of several at once), which no property here counts. So is whom the asker asks first while nobody has answered yet, its partner: whoever is asked first, the properties here hold. What the partner is for, the givers' uplinks shared out among the askers, is `../pairing/`'s.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/taking/worlds/n3-cuts
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`.
