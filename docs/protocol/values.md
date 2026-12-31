# How a node gets a value

A node lacks a value: an input of its next step, a range of weights, a token. Some node may hold it, or may be about to produce it, and that node may fail at any moment. The rules here make sure of one thing. **If some running node that can be reached goes on holding a value, whoever lacks it gets it.** They also try to be quick and cheap about it, but everything above them stands on that sentence alone.

## The list of what is missing

What to fetch is not a sequence of events to wait for. After each input, a node works out from its state which values it lacks (`protocol/exchange/missing_values.h`, `protocol/serving/run_inputs.h`):

- the inputs of the step it is at and of the next few (`fetch_ahead_steps`);
- what it needs to produce a value that another node has asked of it;
- requests and tokens that its headers lack;
- values that the log of its stage lacks and another node's log has;
- ranges of weights and tables that its storage is to hold, and of a snapshot that it is to pull, with the logged values that whoever installs that snapshot needs.

A value leaves the list when it is here, or when nothing needs it any more. Until then it is asked for again and again. A lost datagram, a provider that was destroyed and a provider that had nothing are thus one case: the value is still on the list.

## Whom to ask

A node asks one node at a time for a value (an optimization may add a second ask; [`optimizations.md`](optimizations.md)). It chooses in this order (`protocol/exchange/fetch_target.h`, `Fetcher::choose_target`):

1. **a node known to hold the value.** Each node says in its datagrams which shard it is on, what its storage holds, and how far its log of the request goes. To a node of another stage it also says how far it has that stage's log, if it has any of it. From this the asker tells what the other has (`Holders::holds`). It stays with the holder it has asked, then prefers its counterpart, then takes any other.
2. **nobody, while the value will come by itself**: a sum whose partial sums are on their way is added up here.
3. **the next candidate.** The layout and the roster ([`membership.md`](membership.md)) say which nodes may hold a value: those on the shard that produces it, those that take it as an input, those that left either and still hold its values, those that store the weights (`Graph::candidates`). If no holder is known, the candidates are asked in turn.

The third way is what makes the sentence above true. What a node hears of others may be old, and what it has not heard it does not know. Going round all the candidates finds a holder that nobody told it of. Everything before it only finds the holder sooner.

The **counterpart** spreads the load. The nodes on a shard that do not count as failed are numbered, and the `i`-th node of the asking shard turns first to the `i`-th node of the providing shard, counted round if there are fewer (`Placement::counterpart`). So the copies of a shard serve different askers.

A holder is passed over while the asker's counterpart is about to produce the value, that is, while it is within `fetch_ahead_steps` of it. One node of a shard is often a little ahead of the others. If everyone who saw that asked it, its uplink would serve them all before its own counterparts, and each would get the value twice. A holder that is giving the value already goes on.

## When to ask again, and when to turn elsewhere

An asked node answers at once, whether it can give the value or not (`Answer`, `protocol/transport/datagram.h`):

| answer | what the asker does |
|---|---|
| held; so many bytes leave the uplink first | stays, as long as pieces arrive or the bytes ahead shrink from one answer to the next |
| held; it is being read or produced | stays: this is said only of work that ends by itself, not of a read that waits behind other work |
| held; no place for the ask | counts it as a holder and goes on with the round at once; for the rest of the round it asks only for what is held |
| not held; the ask is kept | leaves the ask there ([`optimizations.md`](optimizations.md)) |
| not held | goes on to another node; asks this one again in the same round only if a later record of it shows the value |

A long queue that moves is no reason to leave. A queue that stands still is. A **round** ends when every candidate was tried, and then a new one begins, in which a node that was skipped is asked again. A holder that has no place for the ask is waited for: a place comes free as that holder gives. For the rest of that round the ask is left with no node that lacks the value. It is not left with one that will produce it, and the other candidates are asked only for what they hold, which finds a holder that the asker did not know of.

An ask is never owed a value. If the provider is gone or silent, nothing needs to be undone: the ask goes to another node, and what has arrived of the value stays, because the rest is the same from anywhere.

### What an ask says of what its asker has read

What is still missing is asked for again after one **retry interval**, a round trip and a tick, and as much longer as datagrams wait to be read at the asker. A piece may be on its way at that moment, or may have arrived and wait to be read. To send it again would fill the uplink with copies, and most of all when the asker is busiest. So each datagram says until when its sender has read what the receiver sent. It echoes the last stamp it had from the receiver and adds how long after that it went on reading (`read_past_echo_ms`). The provider remembers when each piece left, and compares (`Uplink::enqueue_pieces`):

- A piece that left early enough to have been read by then, with the link's jitter allowed for, and is still asked for, was lost. It is sent again.
- A piece that left later is on its way or waits unread. It is not sent again.

An ask can wait unread too, at the node asked. One that its asker has had time to repeat since, because a datagram stamped a retry interval later or more has come from it, is passed over, and the later one counts (`PeerRecords::is_superseded`).

### How long a wait on another node may last

Every wait on one other node ends after a time that follows from the link and the group's chosen times, not from how far the request is or how many nodes might hold the value. None needs the other node to do anything.

| what goes wrong | what ends the wait | after at most |
|---|---|---|
| an ask, an answer or a piece is lost | the ask is repeated | a retry interval |
| the node asked is silent | it counts as **unresponsive**, and another is asked | `retry_intervals_before_given_up` retry intervals |
| an unresponsive node is back | an ask to it falls due: the interval between them doubles while it is silent, up to a refresh interval | a refresh interval, or at once when it says something |
| the holder's queue stands still | the round goes on without it | two answers that can be compared |
| a holder has no place for the ask | the other candidates are asked for what they hold alone, then the holders again | a retry interval after the round |
| the ask is left with the producer, and another node has the value already | the other node is asked besides | two refresh intervals from when the value holds up a step |
| the node is not known alive by anyone | it counts as failed, and is no longer asked | the failure timeout |

Unresponsive is not failed. The first decides whom to ask and nothing else. The second is the judgement that [`membership.md`](membership.md) describes. The constants are in `Timing` (`protocol/base/settings.h`).

## Pieces

A value travels in pieces, each in a datagram of its own that carries the value's name, the piece's place and the value's size. A piece has no stamp and says nothing of its sender's state, so it may be taken from anyone, in any order (`protocol/transport/pieces.h`). A large value is asked for a window at a time, the next one when half of the last has arrived. Only missing pieces are asked for again.

## Who goes first on an uplink

A node's uplink is slow, and much is asked of it at once: values that steps wait for, ranges of weights, copies. The asks carry a **priority**, by what the asker needs the value for (`Priority`, `protocol/base/names.h`):

| priority | what for |
|---|---|
| `step` | a step waits for it, and the node asked is the one to give it: the asker's counterpart, or, for what no step produces (requests, table rows), whoever holds it. Also all that a node lacks to compute where no other node of its shard is as far: the shard's weights, a snapshot, the log |
| `unpaired_step` | a step waits for it, but the node asked only holds it: another node is the asker's counterpart, or the asker shares its counterpart with one that goes first, or it adds the value up itself |
| `background` | no step waits for it yet: what the log of a node lacks that is behind another of its shard |
| `extra_copy` | any other copy of weights and snapshots, and tables |

The second sentence of `step` is there because every step of the request waits for such a shard. A node fills its log at `step` only when the others on its shard have said that they are no farther, not when it has merely not heard them (`Holders::update_is_holding_up`).

A lower priority leaves only when nothing of a higher one is queued (`protocol/transport/uplink.h`). Within one, each asker has a place for each value, and the places leave in the order they were taken. What a node gives its counterparts leaves its uplink within a step's time, and a whole stage may wait for it. What it is asked for at `unpaired_step` has no such bound, so everything a priority has of its own (its queue, the asks kept for it, what is read for it) the two have apart.

The storage has the same four priorities (`protocol/io/storage.h`). A read for another node goes at the priority of its ask, and a read for the node's own step at `step`; of these, what an earlier step takes goes first. What the logs write of a step goes at `unpaired_step`, because the next step waits for it once `max_unwritten_steps` steps are not written. At `background` the load of a shard or of a snapshot, the writes of the first copy of the shard's weights and those of the log that a node lacked take turns, a part each. At `extra_copy` are the ranges of further copies and the snapshots that the node saves. A node begins no further copy while it lacks something that it waits for, unless it has asked every candidate for that and found it nowhere.

The pieces wait in the node, not in the link: the node hands the link only what it sends in the next moments. So a value that a step waits for passes a queue of further copies at once, and a piece of the two lower priorities that nobody asks for any more is dropped from the queue.

On the other side, a node asks for no more at once than its downlink takes. A range, or a value that fills a log, needs a **provider slot**, whatever waits for it, and there are as many slots as uplinks fit in the downlink, two at the least (`protocol/exchange/provider_slots.h`). Only time frees a slot: when the node was last asked so long ago that nothing it sends for that ask can still arrive. Reads from the storage for others have a quota for each priority (`protocol/exchange/reads_for_peers.h`).

## Values that exist only when asked for

Almost every value is produced because a node computes its steps. Two are produced on demand (`protocol/serving/on_demand_values.h`). A shard's partial sum of the head needs the last stage's output, which its own steps never take, so a node of an earlier stage fetches that output and produces the partial sum when the last stage asks for it. And a node that stores the tables gives the rows of a step to a node that lacks them, once it has the step's tokens. If the token is missing, it gets that first.
