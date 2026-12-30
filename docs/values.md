# How a node gets a value

A node lacks a value: an input of its next step, a range of weights, a token. Some node may hold it, or may be about to produce it, and that node may fail at any moment. The rules here make sure of one thing. **If some running node that can be reached goes on holding a value, whoever lacks it gets it.** They also try to be quick and cheap about it, but everything above them stands on that sentence alone.

## The list of what is missing

What to fetch is not a sequence of events to wait for. After each input, a node works out from its state which values it lacks (`protocol/exchange/missing_values.h`, `protocol/serving/run_inputs.h`):

- the inputs of the step it is at and of the next few (`fetch_ahead_steps`);
- what it needs to produce a value that another node has asked of it;
- requests and tokens that its headers lack;
- values that the log of its stage lacks and another node's log has;
- ranges of weights and tables that its storage is to hold, and of a snapshot that it is to pull.

A value leaves the list when it is here, or when nothing needs it any more. Until then it is asked for again and again. A lost datagram, a provider that was destroyed and a provider that had nothing are thus one case: the value is still on the list.

## Whom to ask

A node asks one node at a time for a value (an optimization may add a second ask; [`optimizations.md`](optimizations.md)). It chooses in this order (`protocol/exchange/fetch_target.h`, `Fetcher::choose_target`):

1. **a node known to hold the value.** Each node says in its datagrams which shard it is on, what its storage holds, and how far its log of the request goes. From that `Graph::holds` tells what it has. A node stays with the holder it has asked, then prefers its counterpart, then takes any other.
2. **nobody, while the value will come by itself**: a sum whose partial sums are on their way is added up here.
3. **the next candidate.** The layout alone says which nodes may hold a value: those on the shard that produces it, those that take it as an input, those that store the weights (`Graph::candidates`). If no holder is known, the candidates are asked in turn.

The third way is what makes the sentence above true. What a node hears of others may be old, and what it has not heard it does not know. Going round all the candidates finds a holder that nobody told it of. Everything before it only finds the holder sooner.

The **counterpart** spreads the load. The nodes on a shard are numbered, and the `i`-th node of the asking shard turns first to the `i`-th node of the providing shard. So the copies of a shard serve different askers, and one that is ahead of the others is not asked by everyone.

## When to ask again, and when to turn elsewhere

An asked node answers at once, whether it can give the value or not (`Answer`, `protocol/transport/datagram.h`):

- **held**, with how many bytes leave its uplink first, or that it must read or produce the value before it can send it;
- **not held**, and, with kept asks on, whether it keeps the ask until it has the value.

The asker acts on this as follows.

- It stays with a holder as long as that is worth it: pieces arrive, or the bytes ahead shrink from one answer to the next. A long queue that moves is no reason to leave. A queue that stands still is.
- It asks again for what is missing after one **retry interval**, a round trip and a tick. A piece may still be on its way when the ask is repeated, so the provider sends again only what it sent long enough ago, or what the asker says was lost.
- A node that leaves asks unanswered for several retry intervals is **unresponsive**. No value is asked of it until it answers a probe. This is not the judgement that it has failed: it decides whom to ask and nothing else.
- A round ends when every candidate was tried, and then a new one begins. A node that was skipped is asked again.

An ask is never owed a value. If the provider is gone or silent, nothing needs to be undone: the ask goes to another node, and what has arrived of the value stays, because the rest is the same from anywhere.

## Pieces

A value travels in pieces, each in a datagram of its own that carries the value's name, the piece's place and the value's size. A piece has no stamp and says nothing of its sender, so it may be taken from anyone, in any order (`protocol/transport/pieces.h`). A large value is asked for a window at a time, the next one when half of the last has arrived. Only missing pieces are asked for again.

## Who goes first on an uplink

A node's uplink is slow, and much is asked of it at once: values that steps wait for, ranges of weights, copies. The asks carry a **priority**, by what the asker needs the value for (`Priority`, `protocol/base/names.h`):

| priority | what for |
|---|---|
| `step` | a step waits for it, and the node asked is the one to give it: the asker's counterpart, or, for what no step produces (requests, table rows), whoever holds it |
| `unpaired_step` | a step waits for it, but the node asked only holds it: another node is the asker's counterpart, or the asker adds the value up itself |
| `background` | no step waits for it yet: gaps in the logs, and the first copy of what the asker's own shard needs, its weights and a snapshot |
| `extra_copy` | any other copy of weights, tables and snapshots |

A lower priority leaves only when nothing of a higher one is queued (`protocol/transport/uplink.h`). Within one, each asker has a place for each value, and the places leave in the order they were taken. What a node gives at `step` leaves its uplink within a step's time, and a whole stage may wait for it. What it is asked for at `unpaired_step` has no such bound, so everything a priority has of its own (its queue, the asks kept for it, what is read for it) the two have apart.

The storage has the same four priorities (`protocol/io/storage.h`). What is read or written there goes by what waits for it. At `step` is what a node reads for its own step or for a node that it is the one to give the value to. At `unpaired_step` is what it reads for the steps of other nodes, and what its logs write, because the next step waits for them once `max_unwritten_steps` steps are not written. Neither has a bound within a step, so the two go in the order they were asked. Of the first kind, what an earlier step takes goes first. At `background` a load, the weights, the snapshot and the log that a node lacks take turns, a part each. At `extra_copy` is all that no node would miss at once: further copies, and the node's own snapshots. A node begins no further copy while it lacks something that it waits for, unless it has asked every candidate for that and found it nowhere.

The pieces wait in the node, not in the link: the node hands the link only what it sends in the next moments. So a value that a step waits for passes a queue of weights at once, and a value that nobody asks for any more is dropped from the queue.

On the other side, a node asks for no more at once than its downlink takes. A range, or a value that fills a log, needs a **provider slot**, whatever waits for it, and there are as many slots as uplinks fit in the downlink, two at the least (`protocol/exchange/provider_slots.h`). Reads from the storage for others have a quota for each priority (`protocol/exchange/reads_for_peers.h`).

## Values that exist only when asked for

Almost every value is produced because a node computes its steps. Two are produced on demand (`protocol/serving/on_demand_values.h`). A shard's partial sum of the head needs the last stage's output, which its own steps never take, so a node of an earlier stage fetches that output and produces the partial sum when the last stage asks for it. And a node that stores the tables gives the rows of a step to a node that lacks them, once it has the step's tokens. If the token is missing, it gets that first.
