# spec/exchange/provider-slots/

`ProviderSlots.tla` checks how many nodes have pieces on their way to one fetcher at once. A value fetched in the background is asked of at most `SlotCount` nodes at a time, a slot each. A node the fetcher switched from (it asks another, or has the value) may still be sending what it was asked for: it keeps its slot until the ask **expires**. Too early, and more than `SlotCount` nodes send at once; never, and the slots leak and the value is not taken. `../fetch` and `../many-fetchers` check whom a fetcher turns to and when it switches; neither counts who still sends to it.

## The rule

An ask expires `StallTimeout` and two one-way delays after the fetcher last asked the node (`AskExpired`, `SlotExpiry`), and by nothing else.

| rule | operator | what it says |
|---|---|---|
| the other side of it | `DropsQueueAfter` | a node that was not asked again for `StallTimeout`, counted from when the ask came, sends nothing more of what it queued |
| the bound is hard | `SlotsFull` | with `SlotCount` slots taken no node without one is asked |
| the round waits | `IsNextInRound` | with no slot free the round stops before a node that has none. Were it to pass over that node, it would come round to those that have the slots, and each ask renews a slot |
| ... and asks past it | `MayBeAskedPastStop` | while it stops, those that have a slot are asked, each once: one of them may hold the value, and what they are asked renews a slot no more than once. (The model forgets whom it asked so when the round goes on; the program not before the next round, so it asks no more) |
| sent once | `SentLately` | a piece sent less than a round trip ago is not queued again |

Three things free no slot, though they look as if they could:

- that the node answered that it does not hold the value (`AnswerFreesSlot`): a piece it sent before may come after the answer;
- that it restarted (`RestartFreesSlot`): the fetcher's last ask may come to it after it did, and its storage still holds the value;
- that every piece asked of it has come from it (`PieceFreesSlot`). It would free a slot sooner, and the bound holds with it as well, but only while a node that was killed is down for longer than a round trip: one back sooner does not know what it sent, and sends it again on the fetcher's last ask (`expires-once-all-came`). The time stands on no such premise (`2-nodes-1-slot-1-restart-at-once`).

## The model

- One fetcher, one value of `PieceCount` pieces; it asks for the first `WindowPieces` it lacks: `WindowPieces` is the window. It asks one node at a time; the others with a slot are nodes it switched from. The next is asked in turn.
- Time is in ticks, all clocks together, as in `../../evidence/node-liveness`: the rule is a relation of two clocks, and can be told from its neighbours by nothing less. A datagram takes at most `MaxTransit` ticks: no tick goes by while one is due.
- Pieces queue at a node in the order they were asked for; one asked for again because it was lost goes behind the rest of its window. One leaves a tick, but for `MaxOthersFirst` times that the node sends something of others' first.
- The fetcher switches from a node that provided nothing for `StallTimeout` (`SwitchFromSilentNode`, fair), and at any time at all, `MaxSwitches` times (`SwitchForNoReason`), which stands for the rules that compare two answers.
- No ask comes to a node of `MuteNodes`, which holds the value. A node may be killed, `MaxRestarts` times, losing what it had queued and what it knew it sent, and restarts `MinDownTicks` ticks later at the soonest; it may lose the value or come to hold it (`ChangeHolding`); `MaxLosses` datagrams are lost.

What is taken as given:

| premise | constant | who stands on it |
|---|---|---|
| a datagram takes no longer than the one-way delay the rules reckon with | `MaxTransit <= OneWayDelayTicks` | all of it |
| a node that was killed is down for longer than a round trip | `MinDownTicks > 2 * MaxTransit` | `NoMoreThanOwedAfterSwitch` alone |
| the fetcher asks a node again only once the ask before it and its answer are off the way | in `Ask` | all of it |

**That datagrams come in the order they were sent is not one of them**: every world has `MayReorder = TRUE`. Order would matter to a node's answer that it does not hold the value, and that frees no slot.

Not modelled: an ask that says a piece was lost, on which it is sent again however recently it was sent; answers that say how much is before the value; several values at once (a node that holds two of them for the fetcher is a node with a longer window here).

## Properties

| property | what it says |
|---|---|
| `Fetched` | a value that a node within reach goes on holding is taken |
| `SlotsFreed` | no slot is held for good by a node that is not asked |
| `ProvidersOnWayBounded` | at most `SlotCount` nodes have pieces queued for the fetcher or on their way to it |
| `OnWayHasSlot` | each of those has a slot, from which the one above follows |
| `NoMoreThanOwedAfterSwitch` | a node provides no more after the fetcher switched from it than it had been asked for and had not provided: that is what switching costs |
| `MissingOnWayBounded` | of what one node has on its way, at most a window is missing still |

That no node has more than a window on its way does not hold (checked apart, 10 states): once another node provided a piece of it the window moves on, and the piece stays queued.

## Results

TLC with 2 or 16 workers. Every world checks `TypeOK` and the four invariants (`2-nodes-1-slot-1-restart-at-once` all but `NoMoreThanOwedAfterSwitch`), those marked "live" `Fetched` and `SlotsFreed` too. If not said otherwise a one-way delay is one tick, `StallTimeout` two, the window and the value two pieces.

| world | what it is | live | distinct states | depth |
|---|---|---|---:|---:|
| `worlds/2-nodes-1-slot` | two nodes that hold the value, one slot; one datagram lost, one switch for no reason, one thing of others' sent first | yes | 34,663 | 36 |
| `worlds/2-nodes-1-slot-1-mute` | no ask comes to node 0 | yes | 12,550 | 41 |
| `worlds/2-nodes-1-slot-3-others-first` | a node sends others' things first up to three times; nothing lost | yes | 41,105 | 43 |
| `worlds/2-nodes-1-slot-1-holding-change` | node 0 holds nothing; one node comes to hold the value or loses it | yes | 80,889 | 44 |
| `worlds/2-nodes-1-slot-1-restart` | a node is killed and restarts | yes | 276,632 | 38 |
| `worlds/2-nodes-1-slot-1-restart-at-once` | the same, back at any time, at once as well | yes | 200,296 | 41 |
| `worlds/2-nodes-1-slot-2-tick-delay` | a one-way delay of two ticks, `StallTimeout` three | yes | 139,898 | 44 |
| `worlds/2-nodes-2-slots` | two slots, three pieces; nothing lost | no | 1,746,067 | 42 |
| `worlds/3-nodes-2-slots-1-mute` | three nodes, two slots, no ask comes to node 0; nothing lost | no | 481,842 | 51 |
| `worlds/2-nodes-1-slot-3-pieces-every-fault` | one slot, three pieces, `StallTimeout` three; two lost, two leavings, one change of holding, one kill | no | not run to the end: 8,500,669 | - |

Each broken variant, in `broken/ProviderSlotsBroken.tla`, swapped in by a configuration of `broken/`, fails the property its configuration names; those of `premises/` break a premise, and those of `apart/` show where a change of the rule holds. (With several workers a trace may be a state or two longer than the shortest.)

| configuration | what is changed | result |
|---|---|---|
| `never-expires` | an ask never expires | `Fetched` violated |
| `expires-when-silent-since-first-unanswered` | an ask expires once nothing came of the node for `StallTimeout`, from its first ask without an answer | `ProvidersOnWayBounded` violated, 9 states |
| `expires-when-silent-since-switch` | the same, from when the fetcher switched | `ProvidersOnWayBounded` violated, 9 states |
| `expires-when-long-silent-since-last-piece` | an ask expires once nothing came of the node for `StallTimeout` and two one-way delays, counted from the last piece. (Counted from the switch it holds, later than the rule: `apart/expires-when-long-silent-since-switch`) | `ProvidersOnWayBounded` violated, 13 states |
| `expires-a-tick-early` | an ask expires a tick sooner | `OnWayHasSlot` violated, 8 states: the time is as short as it can be |
| `expires-after-one-delay` | an ask expires at `StallTimeout` and one one-way delay | `ProvidersOnWayBounded` violated, 10 states |
| `premises/transit-longer-than-reckoned` | the premise: a one-way delay of two ticks where the rules reckon with one | `ProvidersOnWayBounded` violated, 11 states |
| `slot-limit-ignored` | a node is asked though no slot is free | `ProvidersOnWayBounded` violated, 7 states |
| `queue-never-dropped` | a node sends what it queued however long ago it was asked | `ProvidersOnWayBounded` violated, 11 states |
| `expires-once-last-piece-came` | an ask expires also once the last piece of the window came; datagrams in order | `ProvidersOnWayBounded` violated, 16 states: a piece before it was lost, and waits to be sent again behind it |
| `expires-once-all-came` | an ask expires also once every piece asked of the node came from it; a node that was killed is back within a round trip | `OnWayHasSlot` violated, 15 states: all came, and the ask still on its way to the node asks it for a piece it no longer knows it sent. Where that node is down for longer all of it holds: `apart/expires-once-all-came-long-downtime` |
| `premises/restart-at-once` | the premise: a node that was killed is back within a round trip | `NoMoreThanOwedAfterSwitch` violated, 15 states |
| `round-passes-over-slotless-nodes` | with no slot free the round passes over a node that has none, and comes round to one that has. No ask comes to node 0: its slot is renewed again and again, and node 1, which holds the value, is never asked | `Fetched` violated |
| `asked-past-stop-again` | while the round stops before a node that has no slot, one that has is asked past it again and again: the same comes of it | `Fetched` violated |
| `restart-frees-slot` | that a node restarted frees its slot | `ProvidersOnWayBounded` violated, 12 states |
| `answer-frees-slot` | that a node answered that it does not hold the value frees its slot | `ProvidersOnWayBounded` violated, 10 states |
| `queues-piece-in-flight-again` | a piece on its way is queued again | `NoMoreThanOwedAfterSwitch` violated, 13 states |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/provider-slots/worlds/2-nodes-1-slot
```
