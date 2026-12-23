# spec/4-exchange/awaiting/

`Awaiting.tla` checks how a node takes a value before it is made: what it says it awaits of another node, and what that node does with it. `../taking` and `../turns` check the core, where every ask is of a node that may hold the value now and nothing of an ask is kept. This module checks what is put on top of the core so that a value costs no trip once it is made, for one value and one node that lacks it (the taker).

It is a first cut: one value, no cut paths, no value made when asked for, no node that is on another shard than the layout says. What it leaves out is listed at the end.

## The model

**The plan.** The layout names the nodes that make the value (the first `P`), the first of them the taker's counterpart (`OWN`). That a planned node gives the value needs no evidence; it is only ever refuted: it does not answer the taker's own asks, or it said, after the taker began to lack the value, that it neither holds it nor is to make it. What it said before that is older than the question and refutes nothing. Another node holding the value is no reason to leave the plan.

**The list.** What the taker awaits of a node is something the taker says of itself, whole: each time it is said, the node keeps that and nothing of what it kept before (by the list's version). A node gives a value on the list once it holds it. Said the same list again it gives nothing again, unless the taker has heard the node since the node gave and awaits the value still: then what was given was lost. The same holds of an ask by name.

**The core stays.** With no source, or the value holding the taker up for a period, the taker asks its candidates in turn by name: a node that holds the value gives it, and nothing is kept of such an ask.

**Order.** A node's datagrams come to the taker in the order sent, or are lost. That is what lets "the taker has heard the node since it gave" mean the give was lost; a network that lets one datagram overtake another makes the overtaken one count as lost until it comes.

Each piece of state has one owner:

| state | whose |
|---|---|
| `up`, `holds`, `makes` | the world's |
| `want`, `has`, `blocked` | the taker's need |
| `view`, `since`, `quiet`, `waiting`, `heardgen` | the taker's evidence of a node (`since`: heard after it began to lack the value) |
| `said`, `saidver`, `heardver` | the taker's list to a node: what it last said, its version, the version the node answered |
| `last`, `skipped` | the taker's search |
| `glist`, `gver` | a node's copy of the taker's list |
| `gen` | a node's giving: how many times it gave the value |

The source is no state: it is drawn from the need and the evidence each time (the first planned node not refuted; with none, a node that said it holds the value).

## Properties

| property | what it says |
|---|---|
| `Taken` | a value that an up node holds, or is to make, is taken (or wanted no more), whatever the plan came to |
| `Matched` | while nothing befell the counterpart (it did not stop, no datagram between the two was lost, it was never taken as not answering), it is to make the value, and the value has not held the taker up for a period: no other node gave it |
| `Copy` | a node's copy of the taker's list is what the taker said in that version |
| `GivenOnce` | a node gives the value once, and again only as often as what it gave was lost |

## Results

TLC with 16 workers; every world checks the three invariants and `Taken`.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/n2p1` | two nodes, the counterpart planned alone, the other may hold the value from the start; no fault | 3,950 | 1 s |
| `worlds/n2p1-faults` | the same with a datagram lost, a slow answer, the value wanted no more | 304,991 | 6 s |
| `worlds/n2p2-stop` | two planned nodes, one stops; a datagram lost | 271,943 | 8 s |

Each broken variant, in `broken/AwaitingBroken.tla`, fails the property its configuration names:

| configuration | swapped in | result |
|---|---|---|
| `refuted-by-old` | `Refuted <- RefutedByOld`: whatever the taker last heard of a node refutes it, however old | `Matched` violated: what the counterpart said before the taker began to lack the value takes the taker off the plan, and the other node gives |
| `list-adds` | `ListArrives <- ListArrivesAdds`: a node adds a list to what it kept | `Copy` violated: what the taker awaits no more stays with the node |
| `find-with-no-source-only` | `Find <- FindNoSource`: no search while the value is awaited of a node | `Taken` violated: what the source gave is lost, and the taker waits on it for ever |

The first run of the model found one thing in the rule itself: an ask by name that came to a node while what it had given was on its way made it give again, each time. Hence the rule above, for a list said again and for an ask by name alike.

## Not in this cut

- a node refuted by where it is (on another shard, holding the coordinator's role) or by being past the step: said once, that does not grow old;
- a planned node that is to make the value later than the taker needs it;
- the wait before a node that holds the value is taken over a slow source;
- values made when asked for, and several values of one pair;
- a node that gives to a taker it asks itself and that does not answer;
- the requester.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/awaiting/worlds/n2p1-faults
```
