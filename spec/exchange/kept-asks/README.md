# spec/exchange/kept-asks/

`KeptAsks.tla` checks how a node takes a value before it is produced: what it says it awaits of another node, and what that node does with it. `../fetch` and `../fetch-several` check the core, where every ask is of a node that may hold the value now and nothing of an ask is kept. This module checks what is put on top of the core so that a value costs no one-way delay once it is produced, for one value and one node that lacks it (the fetcher).

It is a first cut: one value, no cut paths, no value produced when asked for, no node that is on another shard than the layout says. What it leaves out is listed at the end.

## The model

**The plan.** The layout names the nodes that produce the value (the first `PlannedCount`), the first of them the fetcher's counterpart (`CounterpartNode`). That a planned node provides the value needs no evidence; it is only ever refuted: it does not answer the fetcher's own asks, or it said, after the fetcher began to lack the value, that it neither holds it nor is to produce it. What it said before that is older than the question and refutes nothing. Another node holding the value is no reason to leave the plan.

**The list.** What the fetcher awaits of a node is something the fetcher says of itself, whole: each time it is said, the node keeps that and nothing of what it kept before (by the list's version). A node provides a value on the list once it holds it. Said the same list again it provides nothing again, unless the fetcher has heard the node since the node provided and awaits the value still: then what was given was lost. The same holds of an ask by name.

**The core stays.** With no source, or the value holding the fetcher up for a period, the fetcher asks its candidates in turn by name: a node that holds the value provides it, and nothing is kept of such an ask.

**Order.** A node's datagrams come to the fetcher in the order sent, or are lost. That is what lets "the fetcher has heard the node since it provided" mean that what it provided was lost; a network that lets one datagram overtake another makes the overtaken one count as lost until it comes.

Each piece of state has one owner:

| state | whose |
|---|---|
| `is_running`, `holds`, `will_produce` | the world's |
| `is_wanted`, `has_value`, `is_blocked` | the fetcher's need |
| `last_heard`, `heard_since_missing`, `is_unresponsive`, `awaiting_answer`, `highest_provided_count_heard` | the fetcher's evidence of a node (`heard_since_missing`: heard after it began to lack the value) |
| `said_ask_left`, `said_version`, `answered_version` | the fetcher's list to a node: what it last said, its version, the version the node answered |
| `last_asked`, `skipped_rounds` | the fetcher's search |
| `kept_ask`, `kept_version` | a node's copy of the fetcher's list |
| `provided_count` | a node's providing: how many times it provided the value |

The source is no state: it is drawn from the need and the evidence each time (the first planned node not refuted; with none, a node that said it holds the value).

## Properties

| property | what it says |
|---|---|
| `Fetched` | a value that a running node holds, or is to produce, is taken (or wanted no more), whatever the plan came to |
| `OnlyCounterpartProvides` | while nothing befell the counterpart (it did not be killed, no datagram between the two was lost, it was never taken as not answering), it is to produce the value, and the value has not held the fetcher up for a period: no other node provided it |
| `KeptIsWhatWasSaid` | a node's copy of the fetcher's list is what the fetcher said in that version |
| `ProvidedOnce` | a node provides the value once, and again only as often as what it provided was lost |

## Results

TLC with 16 workers; every world checks the three invariants and `Fetched`.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/2-nodes-1-planned` | two nodes, the counterpart planned alone, the other may hold the value from the start; no fault | 3,950 | 1 s |
| `worlds/2-nodes-1-planned-1-lost-1-slow-1-withdrawal` | the same with a datagram lost, a slow answer, the value wanted no more | 331,310 | 6 s |
| `worlds/2-nodes-2-planned-1-kill-1-lost` | two planned nodes, one is killed; a datagram lost | 271,943 | 8 s |

Each broken variant, in `broken/KeptAsksBroken.tla`, fails the property its configuration names:

| configuration | swapped in | result |
|---|---|---|
| `refuted-by-old-word` | `IsRefuted <- RefutedByOldWord`: whatever the fetcher last heard of a node refutes it, however old | `OnlyCounterpartProvides` violated: what the counterpart said before the fetcher began to lack the value takes the fetcher off the plan, and the other node provides |
| `kept-ask-only-grows` | `KeptAfterList <- KeptAddsUp`: a node adds a list to what it kept | `KeptIsWhatWasSaid` violated: what the fetcher awaits no more stays with the node |
| `searches-only-without-source` | `MaySearch <- SearchesOnlyWithoutSource`: no search while the value is awaited of a node | `Fetched` violated: what the source provided is lost, and the fetcher waits on it for ever |

The first run of the model found one thing in the rule itself: an ask by name that came to a node while what it had provided was on its way made it provide again, each time. Hence the rule above, for a list said again and for an ask by name alike.

## Not in this cut

- a node refuted by where it is (on another shard) or by being past the step: said once, that does not grow old;
- a planned node that is to produce the value later than the fetcher needs it;
- the wait before a node that holds the value is taken over a slow source;
- values produced when asked for, and several values of one pair;
- a node that provides to a fetcher it asks itself and that does not answer;
- the requester.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/kept-asks/worlds/2-nodes-1-planned-1-lost-1-slow-1-withdrawal
```
