# spec/4-exchange/slots/

`Slots.tla` checks how many nodes have pieces on their way to one asker at once. A value fetched in bulk is asked of at most `M` nodes at a time, a slot each. A node the asker left (it moved on, or has the value) may still be sending what it was asked for: it keeps its slot until that is **void**. Void too early, more than `M` nodes send at once; never, the slots leak and the value is not taken. `../taking` and `../crowd` check whom an asker turns to and when it moves on; neither counts who still sends to it.

## The rule

What a node was asked for is void, whichever comes first,

- `STILL` and two trips after the asker last asked it (`Lapsed`, `VOID`);
- once every piece asked of it has come from it (`Came`): not one that came of another node, and not the last of the window alone.

The first is what the bound and the freeing stand on: without the second both hold as well, also where a node that stopped is back at once (checked apart: 84,294 distinct states with the invariants but `OwedALeave`; 5,852 with `Taken` and `SlotsFreed`). The second frees a slot sooner.

| rule | operator | what it says |
|---|---|---|
| the other side of the first | `Drops` | a node that was not asked again for `STILL`, counted from when the ask came, sends nothing more of what it queued |
| the bound is hard | `Full` | with `M` slots taken no node without one is asked |
| sent once | `OnItsWay` | a piece sent less than a round trip ago is not queued again |

Two things void nothing, though they look as if they could: that the node answered that it does not hold the value (`NayFrees`), for a piece it sent before may come after the answer; that it started again (`OnRestart`), for the asker's last ask may come to it after it did, and its storage still holds the value.

## The model

- One asker, one value of `PIECES` pieces; it asks for the first `AHEAD` it lacks: `AHEAD` is the window. It asks one node at a time; the others with a slot are nodes it left. The next is asked in turn.
- Time is in ticks, all clocks together, as in `../../5-evidence/hearsay`: the rule is a relation of two clocks, and can be told from its neighbours by nothing less. A datagram takes at most `D` ticks: no tick goes by while one is due.
- Pieces queue at a node in the order they were asked for; one asked for again because it was lost goes behind the rest of its window. One leaves a tick, but for `Q` times that the node sends something of others' first.
- The asker leaves a node that gave nothing for `STILL` (`Passes`, fair), and at any time at all, `MOVES` times (`Moves`), which stands for the rules that compare two answers.
- No ask comes to a node of `MUTE`, which holds the value. A node may stop, `RESTARTS` times, losing what it had queued and what it knew it sent, and starts again `DOWN` ticks later at the soonest; it may lose the value or come to hold it (`Turn`); `LOSSES` datagrams are lost.

What is taken as given:

| premise | constant | who stands on it |
|---|---|---|
| a datagram takes no longer than the trip the rules reckon with | `D <= TRIP` | all of it |
| a node that stopped is down for longer than a round trip | `DOWN > 2 * D` | `Came`, `OwedALeave`; not the time |
| the asker asks a node again only once the ask before it and its answer are off the way | in `Ask` | all of it |

**That datagrams come in the order they were sent is not one of them**: every world has `REORDER = TRUE`. `Came` counts each piece by itself, so which comes first does not matter, and no second copy of one is on its way, for a piece sent less than a round trip ago is not queued again. Order matters to a node's answer that it does not hold the value, and that voids nothing.

Not modelled: an ask that says a piece was lost, on which it is sent again however recently it was sent (a piece said lost that was only late comes twice, and `Came` counts it once); answers that say how much is before the value; several values at once (a node that holds two of them for the asker is a node with a longer window here).

## Properties

| property | what it says |
|---|---|
| `Taken` | a value that a node within reach goes on holding is taken |
| `SlotsFreed` | no slot is held for good by a node that is not asked |
| `OnWayBounded` | at most `M` nodes have pieces queued for the asker or on their way to it |
| `Covered` | each of those has a slot, from which the one above follows |
| `OwedALeave` | a node gives no more after it was left than it had been asked for and had not given: that is what leaving costs |
| `WantedEach` | of what one node has on its way, at most a window is wanted still |

That no node has more than a window on its way does not hold (checked apart, 10 states): once another node gave a piece of it the window moves on, and the piece stays queued.

## Results

TLC with 4 workers on a busy machine. Every world checks `TypeOK` and the four invariants, those marked "live" `Taken` and `SlotsFreed` too. If not said otherwise a trip is one tick, `STILL` two, the window and the value two pieces.

| world | what it is | live | distinct states | depth |
|---|---|---|---:|---:|
| `worlds/n2m1` | two nodes that hold the value, one slot; one datagram lost, one leaving for no reason, one thing of others' sent first | yes | 15,135 | 35 |
| `worlds/n2m1-mute` | no ask comes to node 0 | yes | 5,666 | 38 |
| `worlds/n2m1-slow` | a node sends others' things first up to three times; nothing lost | yes | 17,945 | 43 |
| `worlds/n2m1-turns` | node 0 holds nothing; one node comes to hold the value or loses it | yes | 35,001 | 42 |
| `worlds/n2m1-restart` | a node stops and starts again | yes | 120,743 | 37 |
| `worlds/n2m1-trip2` | a trip of two ticks, `STILL` three | yes | 60,549 | 42 |
| `worlds/n2m2` | two slots, three pieces; nothing lost | no | 1,564,512 | 41 |
| `worlds/n3m2` | three nodes, two slots, no ask comes to node 0; nothing lost | no | 80,984 | 43 |
| `worlds/n2m1-faults` | one slot, three pieces, `STILL` three; two lost, two leavings, one turn, one stop | no | 11,555,332 | 54 |

Each broken variant, in `broken/SlotsBroken.tla`, swapped in by a configuration of `broken/`, fails the property its configuration names. (With several workers a trace may be a state or two longer than the shortest.)

| configuration | what is changed | result |
|---|---|---|
| `never-void` | void only once it all came | `Taken` violated |
| `void-by-first-unanswered` | void once nothing came of the node for `STILL`, from its first ask without an answer | `OnWayBounded` violated, 9 states |
| `void-by-gap` | the same, from when the asker left | `OnWayBounded` violated, 9 states |
| `void-by-gap-since-the-piece` | void once nothing came for `STILL` and two trips, counted from the last piece. (Counted from the leaving it holds, later than the rule: checked apart, 27,805 states) | `OnWayBounded` violated, 13 states |
| `a-tick-early` | void a tick sooner | `Covered` violated, 8 states: the time is as short as it can be |
| `one-trip` | void at `STILL` and one trip | `OnWayBounded` violated, 10 states |
| `trip-longer` | the premise: a trip of two ticks where the rules reckon with one | `OnWayBounded` violated, 11 states |
| `soft-cap` | a node is asked though no slot is free | `OnWayBounded` violated, 7 states |
| `never-dropped` | a node sends what it queued however long ago it was asked | `OnWayBounded` violated, 11 states |
| `last-piece` | all came once the last piece of the window did; datagrams in order | `OnWayBounded` violated, 17 states: a piece before it was lost, and waits to be sent again behind it |
| `quick-restart` | the premise: a node that stopped is back within a round trip | `Covered` violated, 15 states: all came, and the ask still on its way to the node asks it for a piece it no longer knows it sent |
| `quick-restart-owed` | the same, the time alone voiding | `OwedALeave` violated, 15 states |
| `void-on-restart` | that a node started again voids | `OnWayBounded` violated, 12 states |
| `void-on-nay` | that a node answered that it does not hold the value voids | `OnWayBounded` violated, 10 states |
| `sent-again` | a piece on its way is queued again | `OwedALeave` violated, 13 states |

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/slots/worlds/n2m1
```
