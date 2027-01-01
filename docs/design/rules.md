# The rules

This page states what the protocol must do, as briefly as it can be stated: the principle every rule follows from, what a node may conclude about others, who makes each decision, and what is guaranteed. How the mechanisms work is explained in [`../protocol/`](../protocol/model.md), and why the design has this shape in [`choices.md`](choices.md). Names in `this form` after a rule are properties of the models under [`spec/`](../../spec/README.md) that check it.

## The principle

The computation is deterministic, so every bit of a value is determined by its name: which request, which step, which stage or shard. A wrong judgement by any node can therefore delay the answer and cannot change it. Completion is built on the same fact, through one sentence:

> A node moves forward on what it has, never on a conclusion that something is missing.

Three rules make this concrete. Dropping any one of them leaves a feasible situation in which the request stops for ever.

1. A node that says it has something can produce it. What it reports and what it gives come only from its log, its storage and the step it is computing. `SaysOnlyWhatItHolds`, `KvCacheWithinLog`
2. A node that needs a value asks the nodes that might have it, one after another, and never concludes that the value is gone. A value nobody holds is computed again by the stage that produces it, as an ordinary step. `NoStall`, `Fetched`
3. A fact that others need in order to progress is held in more than one place, in storage, and can be located. The request, its tokens and each requester's latest number are in every node's storage, and the roster says where everything else is. `AcceptedCompleteAtRest`, `HolderIsFound`

Four negative judgements cannot be avoided. Each node makes them for itself, and each is arranged so that a wrong guess costs work and nothing else.

| judgement | grounds | if it is wrong |
|---|---|---|
| this node has failed | nothing has been heard of it being alive for the failure timeout `F`, directly or relayed | another node is asked, and the node is restored when it is heard of again |
| no node serves this shard | every node the roster places on it has failed | one node more than needed moves there |
| no request number is larger than the one I heard | a node reported a number to the requester | two requests share a number; both are computed, in order |
| no running node says this request is complete | for a full `F`, no running node has said so directly | a finished request is computed again for a while; the KV cache dropped for it is replayed later |

No rule reads "nobody has this value", "it will not be computed", "the world is infeasible" or "the requester is gone".

## What is assumed

Nodes fail by stopping. A node may restart with empty memory and intact storage, or with its storage wiped as well, and a path between two nodes may be cut. Nodes do not lie. Datagrams are lost, duplicated and delayed but not altered, and between two running nodes a datagram sent repeatedly eventually arrives. Storage is either intact or entirely empty. The adversary destroys nodes at random and cannot choose them. The set of nodes is fixed.

Every node can serve every shard, and its storage fits what planning assigns to it. The numbers that nodes use to read each other's messages (the layout, the model's shape, the time constants, the number of computing threads) are fixed before starting and are part of the group's identity, which every datagram carries. Nodes with different numbers do not hear each other, so a mismatch stops the request and produces no wrong answer.

The rules themselves contain no seconds and no bytes, so a different device needs no new check of them.

## What a node keeps

In storage, surviving a restart: the weights and tables the layout assigns, the header of every request it has heard of (the request, its tokens, the requester's latest number), and its log, which holds every value it used or produced at each step of its stage. In memory, lost on restart: the shard it is on, the loaded weights, the KV cache, the roster, how long ago each other node was known alive, and what it is fetching or holding for others.

Other nodes can be waiting on three things that live in memory, and each comes back without anyone else deciding anything: the node's shard (it returns home), its KV cache (it replays its log), and what it held for others (they ask again). This is why a restart needs no coordination.

## The rules

**Values.** A value may be taken from any node that holds it and may be recomputed anywhere. What a node records about another is used only to order whom to ask first; no negative conclusion is drawn from it. A value enters the log the moment it is obtained, and a log with a value that cannot be read is treated as a wiped storage.

**Progress.** Every node of a shard computes the same thing, so losing one does not pause the shard. A node computes the next step as soon as its log and KV cache reach the previous one, asking for the inputs and the sums at the same time as it produces its own part. A node behind its own log replays it, asking nobody. A node whose log is shorter than its stage's fills it in bulk, behind anything a step is waiting for. A node that arrives on a shard, restarts or was wiped follows these same rules and no others. `NoStall`, `NoKvCacheRollback`

**Dropping.** A node drops what it holds of a request only when its own header has every token, when it is told the request has ended, or, for the KV cache alone, when an earlier request takes its turn. Another node saying it has finished is not a reason. `NoLogDroppedEarly`, `NothingKeptOnceOver`

**Evidence.** The later statement of a node stands, which is not always the one that arrived later. A node reports everything its storage holds, because weights cannot be recomputed and an unreported copy might be the last. The roster spreads by gossip between pairs, in an order that differs from node to node and includes failed nodes. The time since a node was last known alive may be overstated and never understated. Failure is the only timeout that concludes anything about another node; every other timer only makes a node ask again or ask someone else. `LaterRecordStands`, `EntriesReachEveryone`, `KilledIsFailed`

**Requests.** A request is queued on a node once it is written there, and every node computes the first request it still has to compute. The requester numbers its own requests and treats one as accepted when `min(M, S)` nodes have said they wrote it. After that the network computes it to the last token whether or not the requester is heard from again, and keeps the answer until the requester ends the request. `RequestKeepsItsPlace`, `QueuesDrain`

**Vacant shards.** Every node computes the same match of spare nodes to vacant shards from its own roster, and the node it names moves. Before leaving, it must hear a running lower-numbered node on its own shard say, after the match, that it is there. The lowest-numbered node of a shard never leaves, so without faults no move empties a shard. `Filled`, `MovesEnd`, `NoMoveVacatesShard`

**Obtaining a value.** The candidates for a value are asked in a round that never ends while the value is missing. "I do not have it" holds for the current round only. A node that claims a value without delivering is moved to the end of the round, and an unresponsive one is skipped for a bounded time. Asks are served in four classes, and what a step is waiting for goes first. Bulk transfers are limited to a fixed number of providers at once, and a provider's slot is freed by a time limit alone. `Fetched`, `NoNeedlessSwitch`

**The node's loop.** On every input a node records it and then does everything its state allows. It keeps nothing of the form "after receiving this, do that", because datagrams are unreliable and state is not. The work for one input is bounded and does not grow with the number of nodes or the length of the request.

**Optimizations.** An optimization may predict, may send extra bytes, and may change when and whom a node asks. It may not change a value, a statement of what a node holds, or any decision below. Each has a switch, and the properties must hold with each one off and with all of them off.

## Who decides what

Only decisions that cannot be undone, or that others act on, are listed. Every other choice a node makes costs time when wrong and can be revised.

| decision | made by | if wrong |
|---|---|---|
| leave the shard for a vacant one | the node that leaves | a shard can be emptied when a fault falls between the answer and the move; it is filled again and no other shard goes back |
| number a request | the requester | two requests share a number; both complete |
| treat a request as accepted | the requester | if every node that wrote it is destroyed before it spreads, the requester submits it again |
| which request to compute | each node | a KV cache is dropped and replayed later |
| end a request | the requester | cannot be wrong |
| drop a request's log and KV cache | each node | extra work only |
| install a snapshot | each node, when its log already reaches the snapshot's step | cannot be wrong when that holds; installing without it would strand the node |
| treat its own storage as failed | the node, when a read or write fails | counts as one wipe |

No decision is made by one node for another, and none needs agreement.

## What is guaranteed

**Correct.** Every token the requester receives is bit-identical to the one obtained by computing the request in one place. This holds in every world. `IdealSafe`

**Complete.** If faults and misjudgements stop and the world is feasible, the first request advances step by step until its last token is written, whether or not its requester speaks, and the queued requests follow. Feasible means that at least as many nodes are running as there are shards and that every shard's weights are stored by a running node. `NoStall`, `QueuesDrain`, `Filled`, `Fetched`

**Thrifty.** When a node loses its KV cache, only that node replays; no other node drops anything or goes back a step. Without faults no node computes a step twice and no move leaves a shard unserved. Once a request has ended, nodes keep nothing of it but the requester's latest number. `NoKvCacheRollback`, `NoMoveVacatesShard`, `NothingKeptOnceOver`

Survival therefore depends on redundancy and not on a majority: with `k` nodes for each shard, `(k − 1)/k` of all nodes may be lost. Spare nodes buy redundancy and no speed. The proof of both directions is in [`proof.md`](proof.md).

Each model checks a part and assumes the rest, and every rule has a deliberately broken variant that a property must catch. What each model covers, assumes and leaves out is in [`spec/README.md`](../../spec/README.md).

## Relations between the time constants

The values are settings. Whatever they are, these must hold, and each failure costs time only.

- `F` is at least one and a half times what a new statement needs to reach every node by gossip; otherwise a few lost datagrams make running nodes look failed.
- The retry interval is at least one round trip; otherwise every ask is repeated before its answer arrives.
- What a node owes the nodes waiting on it in one step can be sent within one step; otherwise bulk transfers never get a turn.
- The protocol's work stays within a small fixed share of a core; otherwise the computation starves.
- A provider's slot expires no earlier than the provider stops sending; otherwise more nodes send at once than the downlink takes.
- A value produced on demand is kept at least until the asker can ask again; otherwise it is produced again on every ask.

After a large loss the first relation is met with less margin than planned. That is accepted: a running node taken as failed causes an extra move and no error.

## What is not handled

Lying nodes, since taking a value from any node depends on nodes not lying. Several requests computed at once. Nodes joining, or weights copied again while destruction continues. A path that stays cut between two nodes that each reach the others. Devices that do not produce identical bits. The protocol has a place for networks whose delays change, which this instance fills with one nominal link, and it is neither measured nor claimed here.
