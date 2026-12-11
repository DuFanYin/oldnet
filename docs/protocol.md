# The protocol

How the nodes and the clients keep a request going while nodes die, stop, come back or are cut off: every rule is in `protocol/` (a node's in `node.h`, a client's in `client.h`), the same code in the simulation ([simulation.md](simulation.md)) and in the runtime's processes ([system.md](system.md#code)). What faults cost on 240 compute nodes: [results/runtime-240-nodes.md](results/runtime-240-nodes.md).

The whole of it is one data rule (a value is pulled by name, and taken from anyone who has it), two decisions (assign a node to a shard no node is on; recompute a request when a shard has no usable state of it), one place that makes them (the request's client), and one time that judges a fault (`gone_ms`: silent this long, a node is not there).

## What keeps tokens right

- A value's name decides its bits. A value is what it is (a token, what a stage hands on, a shard's partial sum, the sum of a stage's partial sums, the request itself, a checkpoint), where it is made and at which step; a step computed on the same state with the same input gives the same bits on any node, in any attempt. So a value is taken from anyone who has it, and a value that comes twice is the same value.
- The compute side takes a step's input only on the state after the step before. A state that missed anything cannot go on; it is replaced, never patched.
- How a request is divided into steps is part of the request: a state depends on which tokens are computed together, so a recomputation divides it the same way (the prompt in pieces of 512 tokens, each in chunks of at most `chunk_len`; then a step per generated token).

So whatever the rules do wrong costs time, never a wrong token. Every run of the simulation and of the runtime is checked against the request computed in one place, bit for bit.

## Records and the directory

- A node's **record** is written by the node alone: the shard it is on, whether it is ready, a version that grows with every change of either and with every restart (64 bits: its incarnation, from its storage, in the high 32, the changes since in the low 32), and for each request its attempt, the last step done and whether its state is usable. Every decision is made from records; there is nothing else to agree on.
- A node tells its record every poll period to its **neighbours** (the nodes on the shards it exchanges values with: its stage's and the same rank's of the stages before and after; the last stage and stage 0 are adjacent), and to whoever asks: a client's poll, a pull it cannot answer.
- What a node has of the others' records is its **directory**, with when it last heard from each, directly or through another node. It is used only to decide whom to ask and whom to tell. Every poll period a node also tells one node picked at random a digest of the versions of the records it has, one number for each group of 32 nodes (a sum of a mix of each node and its version); for the groups whose digests differ, the other answers with its versions of them, and the two send each other the records the other lacks. Every message of this exchange is at most a datagram: what does not fit goes at a later exchange, and an answer that cannot hold every group that differs begins where the last one left off.

## Steps and values

- A node that is ready, holds a request's state after step i − 1 and has step i's input computes step i (R2). Every node of a shard does; none waits for another of its shard.
- A step's input: for stage 0 its tokens (a chunk of the prompt from the request, or the token the step before gave), for the other stages what the stage before hands on. At each all-reduce the compute side gives the shard's partial sum and waits; the protocol gathers the stage's other partial sums, has them added in rank order, and keeps the sum in their place. A step waiting at an all-reduce does not hold up another request's step: that is all that keeps several requests from waiting on each other in a circle.
- Stage 0 keeps to the steps in flight: it starts step i only once the last stage has done step i − `steps_in_flight` in this attempt (`chunks_in_flight` for a prompt's chunks).
- A node keeps what it made (each all-reduce's sum, what its stage hands on) until the last stage is `steps_kept` steps beyond it (R3), and what it took until it has used it.
- A node that lacks a value waits a while (`partial_timeout_ms` for a partial sum, `wait_in_ms` for an input or a token, plus the time the value's bytes take on the links), then pulls it by name, again and again (R4). It pulls from the nodes near it that can have it: those that make it, the nodes of its own shard, and for a token the request's clients. A node pulled from gives the value if it has it, whoever pulls; if not, it answers with its record. When none of the nodes near by gives hope, the node pulls from the whole stage that makes the value and the whole stage that takes it; from their records it can tell when the value is at a dead end: nobody has it and nobody will compute it again. It looks for one only once the answers have not changed for the wait: a node not heard from for a while (after a cut, say) counts as gone, and the first answers back after the cut must not end the wait for the nodes that answer a moment later. Then its record says its state is not usable.

## Pushing

One node of a shard (`pushers`), the lowest-numbered of those whose record says their state is usable, sends what it computes at once to the nodes that will need it, so that they do not have to pull: partial sums to the stage (multicast, in pieces when larger than a datagram; the access switches do not route multicast, so the same datagrams go to each node of the stage under another switch than the sender's, and with none of the stage under its own it does not multicast), what the stage hands on to the next stage's nodes, tokens to stage 0 and the clients. It is a hint, not a decision: two nodes that both push send the same bits twice, and if none pushes the value is pulled. The other nodes of the shard compute all the same and push only when shown that the pushes are not arriving (**rule L**): a value they computed a while ago (`trip_ms` and its bytes at `trip_mbit`) pulled by name, a node pushes too for the next two poll periods. Values are pushed only to nodes that are there (`push_there`).

## Attempts and the client's two decisions

- A request has an **attempt**, carried by every message about it. A node that sees a greater attempt than its own takes it and computes the request from the attempt's start again: the empty state, or the checkpoint the attempt starts from (R6). Tokens are kept: a token does not depend on the attempt it was made in.
- Every poll period the client polls every node for its record (R7). A node is not there once the client itself has waited `gone_ms` for it in vain. What makes it act is taken from the answers to its latest poll only.
- **Assign** (R9): a shard with no node on it (none ready, none loading it, every node last seen on it not there) is given a node that is not the one that stays on its own shard for any request: of a shard's nodes with a usable state, the one farthest on stays (`keep_far`). The assignment names a node to fetch the shard from when the node's storage does not hold it, and for each request the node that stays on the shard the node leaves, with how far its record said it is. The node checks before it leaves (`guard`): it refuses when its record has changed since, or when it holds a usable state that the node named to stay is not farther on than. The farthest of a shard never leaves, whatever several clients believe at the same time.
- **Recompute** (R10): every shard has a ready node, and on some shard no node has a usable state of the request in this attempt, by the nodes' own records or their silence. The attempt goes up by one, and every node that hears of it computes from the attempt's start.
- A client that sees a greater attempt of its request than its own (another client's: a delegate that took the request over) follows it. A request no client asked about for `expire_s` is dropped.

## Checkpoints

A recomputed request goes on from a step every shard has a **checkpoint** of, not from the empty state. A checkpoint is a shard's state after a step, with the request's tokens up to it. Every node of the shard takes one at the prompt's last step and every `checkpoint_every` generated tokens after it, and the shard's pusher sends it to the nodes that store the shard: a shard's nodes all gone is what makes a recomputation needed, so the checkpoint has to leave the shard. Values are fixed, so a checkpoint does not depend on the attempt it was taken in.

A node tells a client that polls it the checkpoints it holds of the client's request. The client's common checkpoint is the greatest step every shard has a checkpoint of on a node it heard from; it tells the nodes in its poll, and they drop the older ones. A client recomputes from its common checkpoint, or from the empty state when that is older than the common checkpoint it has told. A node that hears of an attempt takes its own checkpoint of the attempt's start, or pulls it by name from the nodes that store the shard and those of its shard; a node that gave it does not read it and send it again to the same node until it should be there (its bytes on the node's link and `wait_in_ms`: the node that pulls does not know its size, and pulls again after `wait_in_ms`). In the middle of an attempt, a node without a state takes its latest checkpoint between the attempt's start and the last stage's step, and catches up without a recomputation. A checkpoint is read from the storage off the node's loop (`Store::checkpoint_read`), so that a slow storage holds up no message and no step: once for the nodes that pull it meanwhile, each sent it when it is read, and taken by the node itself only if it is still the one it would start from then (its record says its state usable meanwhile, and it does not pull that checkpoint from others); one that cannot be read is forgotten. A pull of a checkpoint the node has but sends later (being read, or on its way) is answered with its record and no "no": the node pulling may not have heard of a node that stores its shard, and must not take it for gone and that checkpoint for a dead end. With `checkpoint_every` at most `steps_kept`, a shard that loses all its nodes goes on from a checkpoint.

## The whole state from a node of the same shard

A node without a usable state of a request asks the nodes of its own shard for theirs (`state_transfer`); one whose state is usable gives it whole, taken between two steps, with every token it has. So a node assigned to a shard, or restarted with its memory empty, catches up without a recomputation as long as one node of its shard has the request.

## Asking through a third node

A node or a client that has not heard from the one it asks for two poll periods also sends its question through a few nodes it does hear (`relays`), and the answer comes back the same way (`relay`). So two endpoints that cannot reach each other while both reach a third still ask and answer each other, and neither takes the other for gone. Only questions go this way (a value pulled by name, the whole state asked for, a client's poll, an assignment) and their answers; what is pushed and what is told every period goes directly or not at all. A node reaches another directly only if it heard it directly (`relay_direct`).

## Requests in their prompt at once

A step of a prompt's chunk is the most a node holds for a request. A node of stage 0 starts a request's step 0 only while fewer than `n_pre` requests before it are in their prompt, in an order every node takes alike: when the client began the request, by its clock, then the request's number. Nodes learn of requests at different times: a node that started a later request and finds an earlier one waiting gives the later one back, if neither it nor any node it heard of has done that one's step 0.

## Settings

The protocol's settings are `Settings` in `protocol/layout.h`, set by name: `set <name> <value>` in the plan file, `--set name=value` to `experiments.run` and to `simulate`. The defaults are those measured on 240 compute nodes, each equivalent to a Milk-V Duo 256M (224 shards of 200 MiB nodes on 100 Mbit links, [results/runtime-240-nodes.md](results/runtime-240-nodes.md#the-settings)).

| setting | default | what |
|---|---|---|
| `poll_ms` | 1000 | the poll period: a node tells its record, a client polls |
| `gone_ms` | 4000 | silent this long: not there |
| `partial_timeout_ms` | 20 | an all-reduce's partial sum not in after this long is pulled |
| `wait_in_ms` | 500 | ... a stage's input, a token |
| `steps_kept`, `steps_in_flight` | 16, 16 | decode steps: a value made is kept until the last stage is this many on; stage 0 at most this many ahead of the last stage |
| `chunks_kept`, `chunks_in_flight` | 1, 14 | the same for a prompt's chunks |
| `chunk_len` | 8 | tokens in a chunk of a prompt |
| `ahead_kb` | 1024 | partial sums that came before their all-reduce, kept up to this much |
| `pushers` | 1 | nodes of a shard that push what they compute |
| `trip_ms`, `trip_mbit` | 20, 25 | a value pulled this long after it was computed (plus its bytes at this rate): its push was lost (rule L) |
| `checkpoint_every` | 16 | generated tokens between checkpoints (0: none) |
| `n_pre` | 1 | requests a node of stage 0 has in their prompt at once (0: no limit) |
| `expire_s` | 600 | a request no client asked about this long is dropped |
| `state_transfer`, `relay`, `guard`, `keep_far`, `push_there`, `relay_direct` | on | the features above |
| `relays` | 4 | nodes a question is also sent through |
| `link_mbit`, `partial_bytes`, `hidden_bytes` | 100, 8192, 32768 | a node's link and the values' sizes, for how long a value takes to come |
| `datagram_max`, `multicast_max` | 1200, 60000 | the most bytes a message goes as a datagram with, a multicast datagram has (a larger partial sum goes in pieces) |
| `tick_ms` | 25 | the protocol is ticked at least this often |
| `load_retry_ms` | 5000 | a node whose home shard could not be loaded loads it again after this long |
| `ctx` | 0 | positions a node's state holds: a longer request is not taken (0: no limit) |
