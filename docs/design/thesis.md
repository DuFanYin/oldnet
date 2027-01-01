# The thesis

This page states what the project claims, what it takes as given, and what it leaves unclaimed.

## The claim

> A model far larger than any one node is spread over many computing nodes, any of which may be destroyed at any time. As long as the nodes that remain still store every part of the model, inference runs to its end, and every token is correct to the bit.

The claim is about a protocol. Its rules contain no model size, no device specification, no node count and no network speed; those are parameters. What makes the problem hard is the ratio of the model to the node. When one node cannot hold a single layer, each layer has to be cut across, and the model becomes many shards. A larger model on stronger nodes has the same ratio and the same structure.

Three consequences follow, and the rest of the project sets out to show them.

1. Survival depends on redundancy and needs no coordination: no majority, leader, controller or lease.
2. The parameters set a limit and the protocol reaches it. Any protocol that keeps whole copies of the weights needs one surviving node for each shard and each shard's weights in some survivor's storage. This protocol needs nothing more, because no node has a special role. With `k` nodes for each shard, up to `(k − 1)/k` of the nodes can be lost.
3. A rule that judges wrongly costs time and never produces a wrong token.

The result is a survival curve: the share of nodes destroyed at random in one moment, against the probability that the request is still answered in full and correct to the bit. `survival-odds` computes it exactly ([`formulas.md`](formulas.md)). A scheme that needs a majority of each shard's nodes stops at one half, however many spares there are.

## The instance

The repository builds one instance as evidence that the claim can be met. It runs Qwen4-35B-A3B, about 20 GiB, on nodes with 200 MiB of memory and one 0.25 GHz core. The model is cut into 20 stages of 16 shards, served by 320 to 1600 nodes over a wide-area network with 20 ms of one-way delay and 0.1% loss, one request at a time.

Nodes beyond the first 320 do not make a request faster, which is why they are spent on survival. Several requests at once, links whose delays change, and nodes of several kinds have a place in the rules and are left at their simplest value here; nothing is measured or claimed about them.

## The threat

Nodes are destroyed at random, a few at a time or a large part at once. The adversary cannot aim at particular shards. Nodes that fail together, such as those behind one household's connection, are covered when the grouping is unrelated to the node numbers, which are dealt at random at deployment for this reason.

A node can be destroyed, can restart with its storage intact and its memory empty, can stop for a while and come back, or can lose its whole storage. Datagrams are lost and delayed, and the network can be cut. Nodes do not lie.

Against continuing destruction the protocol handles nodes lost for good while enough remain, and nodes that drop out and return while enough are present at any time. It does not re-create lost copies of the weights or admit new nodes.

## What the design rests on

The computation is deterministic: the name of a value fixes every bit of it, whichever node computes it and whenever. So one surviving copy of a value is enough, a recomputed value equals the original, nothing needs consensus, and correctness can be checked bit by bit against a reference. The price is a fixed order of additions, the same operators on every node, and ties between tokens resolved to the lower number.

Safety and liveness are argued separately. That no token is wrong follows from determinism and depends on no judgement. That the request finishes follows from one rule: a node moves forward on what it has, never on a conclusion that something is missing. [`choices.md`](choices.md) gives the decisions that lead there, [`rules.md`](rules.md) the rules, and [`proof.md`](proof.md) the argument.

## What counts as success

| to be shown | criterion | checked by |
|---|---|---|
| safety | no wrong token under any fault | the specifications, checked exhaustively; the simulator's oracle; real processes compared bit by bit with llama.cpp |
| the limit is reached | every case that can finish in theory finishes | simulated destructions against feasibility computed independently; liveness in the specifications |
| bounded pauses | after a destruction the pause is bounded and its parts can be named | simulation and emulation, against the mathematical model |

Speed is a cost of this design and the project does not try to minimize it. A token takes seconds on this network. The requirement is that the figure is honest: a device's time includes everything its one core does for the model, the protocol and the network.

## Not claimed

- Throughput and concurrent requests.
- Behaviour on an unstable network or under high loss.
- Byzantine nodes, bit-identical results across different hardware, deployment on real devices.
- Rebalancing, re-creating copies of the weights, admitting new nodes.
