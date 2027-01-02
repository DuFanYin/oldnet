# OldNet: Distributed Inference Designed to Survive Mass Node Failure

OldNet is a distributed inference system that runs one large model across many small devices. When a large part of them is destroyed at once, the request in progress is still computed to its end, bit for bit the same, as long as the remaining devices can hold one copy of the model.

## Introduction

In the setting of Cyberpunk 2077, the Old Net is an old network abandoned after a catastrophe and cut off from the network people use by a barrier called the Blackwall. Rogue AIs remain in it, running on old devices that nobody maintains, with no centre and no single way to shut them down. OldNet takes its name and its first idea from there.

Behind the setting is an engineering question: when a large model is spread over many small devices, any of which may fail at any time, what design keeps inference from being interrupted? Each of four features of the setting gives one requirement:

| Feature of the setting | Requirement on the system |
|---|---|
| A very large model, many small devices | One device carries only a small part of the model |
| Devices scattered, joined over a wide-area network | Works with high delay, limited uplink bandwidth and packet loss |
| Nobody maintains them; they may fail in batches at any time | Any device can be replaced, and every spare can be put to use |
| No centre | No coordinator, no reliance on a majority, and no client that must stay online |

Existing work that puts large models on low-end devices uses pipeline parallelism: each device takes some of the layers, and the data flows through the devices in turn. A [study](https://www.anthropic.com/research/self-replicating-ai) by Anthropic in October 2026 ran Gemma4-26B-A4B, a model of 26 billion parameters, on 15 TV boxes with 4 GB of memory each, and reports no experiment in which a device fails during a run. [Petals](https://arxiv.org/abs/2312.08361) (2023) lets volunteers' servers leave at any time; the client keeps the inputs it sent to each segment and, when a server fails, replays them to another. OldNet's devices (nodes, from here on) cannot hold even a single layer, so each layer has to be cut further, with several nodes computing one part each and the parts summed, which is tensor parallelism. One failed node then stops the whole group, and this is why the first study did not use it. The setting also has no party that can be relied on: in Petals the inputs needed to rebuild state are kept only by the client, and the request is lost when the client leaves.

At the core of OldNet is Yith, a distributed protocol that needs no coordinator, does not depend on a majority and does not require the client to stay online; the request and the records needed to rebuild state are kept on the nodes. In this project's implementation I cut Qwen4-35B-A3B into 320 shards, using both tensor and pipeline parallelism, and deployed them on emulated nodes with 200 MiB of memory. In an emulated run of 1600 nodes with k = 5, a random strike destroyed 80% of the nodes; the request in progress still completed, and its output was bit for bit the same as without the fault.

## Shards and strikes

### The model and the nodes

Qwen4-35B-A3B has about 20 GiB of weights after 4-bit quantization. A node is specified as an old low-end device: a single CPU core at 0.25 GHz, 200 MiB of memory and 32 GB of storage. Between nodes the one-way delay is 20 ms, the uplink 20 Mbit/s and the packet loss 0.1%.

The model is first cut along its depth into 20 stages of two layers each; each stage is then cut within its layers into 16 pieces, which gives 320 shards. A node holds one shard in memory and computes it. It also holds the weights of 32 shards in storage, and can switch to serving another of those when needed.

A request advances in steps: each token of the answer is one step, and every 8 tokens of the prompt are one step. A step passes through the 20 stages in order. Within a stage, each of the 16 shards computes a part of the result, called a partial sum, and the full result is their sum; a stage takes several such sums. If even one shard has no node, a sum cannot be completed, and the request stops there.

![The model cut into 320 shards; one step within a stage; a node's memory and storage.](figures/structure.svg)

*Figure 1: How the model is cut, one step within a stage, and what a single node holds. A node that fails loses what is in memory; the arrows show how it is rebuilt from storage.*

See [`protocol/model.md`](../protocol/model.md).

### Strikes

Each shard is given k nodes; in the tests k is 1 to 5 and the nodes number at most 1600. The k nodes of a shard perform the same computation at the same time. When a single node fails, the other nodes of its shard already hold the same results, and by the formulas the request is delayed by at most 1.3 seconds.

In the setting, failures come in batches. A large number of nodes failing at the same moment is called a strike below. After a strike some shards have lost all their nodes and others still have several, and the system has to resume the computation with no coordinator. The difficulty lies in three places. A spare can take over from another node only if the two compute exactly the same results, which floating-point arithmetic does not guarantee. The emptied shards have to be filled by spares, but a node cannot know for certain whether another node has failed, and no node can serve as a commander that never fails. And a node that takes over, even if it has the target shard's weights in storage, does not have the state the request has built up on that shard.

## The Yith protocol

The protocol is named after the Great Race of Yith in the Cthulhu Mythos, which survives by moving its minds into new bodies. What survives in this system is the request: when the nodes carrying it fail, its state is rebuilt on other nodes and the computation continues from where it stopped.

For the rules and the choices behind them, see [`design/rules.md`](../design/rules.md) and [`design/choices.md`](../design/choices.md).

### The limit of fault tolerance

A request can continue only if three things hold: the remaining nodes are at least as many as the shards, every shard's weights are still stored on some node, and the request itself is still stored on some node.

After a strike, as long as no further failures follow, Yith's recovery depends on these three conditions only, and every spare may be lost. The spares are (k − 1)/k of all nodes, so how large a loss the system can bear is set by the k chosen at deployment. The table compares, for several ways of recovering, the largest share of nodes that a random strike may destroy while the request still completes with probability 99%:

| Condition for recovery | k = 2 | k = 3 | k = 5 |
|---|---|---|---|
| A fixed coordinator survives | 1% | 1% | 1% |
| Every shard keeps a surviving node (nodes do not move) | 0.6% | 3.2% | 12.6% |
| A majority of the nodes survives | 49.8% | 49.9% | 49.9% |
| The remaining nodes can still hold the model (Yith) | 50% | 66.7% | 80% |

At k = 2 the majority scheme is already close to the limit. From k = 3 on, it cannot use the spares beyond one half.

Two other ways reach the same limit. Petals does so as long as the client stays online: one server for each run of layers is enough, and the layers left empty are taken up by other servers. The other way keeps only the tokens already output and has all nodes recompute the whole request once a shard is vacant, so the pause grows with the length of the request.

The price of reaching the limit is speed: a token takes 6.6 seconds, which the section on cost and limitations breaks down. For the exact statement of the claim and its premises, see [`design/thesis.md`](../design/thesis.md).

### Deterministic computation and named results

Replicas are interchangeable only if their results are the same bit for bit. Floating-point addition is not associative, so a different order of summing can change the low bits of a result. Yith fixes the order in which partial sums are added, requires all nodes to run the same operators on the same kind of processor, and decodes greedily, which removes such differences.

On this basis every intermediate result has a unique name, made of the request, the step, the stage or shard, and which of the sums it is, for example "step 40, stage 3, second sum". Results with the same name have the same content, bit for bit. A node that needs a result can ask any node that holds it; when no node holds it, it can be computed again from its inputs. Replicas need no voting and no versions.

The rest of the protocol follows one principle derived from this: a node's judgement about the state of other nodes may be wrong, and a wrong judgement costs only speed, never the output.

See [`protocol/values.md`](../protocol/values.md).

### The roster and the filling of shards

There is no coordinator among the nodes; each node acts on its own roster. The roster records which shard each other node serves, which weights it has stored, and how long ago it was last known to be alive. Four times a second a node exchanges rosters with another node, and information spreads through the network this way. A node not heard from for more than 4 seconds is treated as failed, and as alive again once it is heard from. Over a wide-area network a failed node cannot be reliably told from a slow one, so such judgements will sometimes be wrong, and what the protocol does is make a wrong one cost as little as possible.

After a strike, spares have to move to the empty shards. The usual way is for a coordinator to assign them, but the coordinator may itself fail; electing one by majority requires more than half of the nodes to survive. Yith lets every node decide for itself where to go. Each node has a fixed number, and a node is a spare when its shard has a surviving node with a smaller number. All nodes pair spares with empty shards by the same rule, preferring a node that already stores the shard's weights. A node computes the pairing on its own roster, and if it appears in a pair it takes that shard as its target. Where rosters agree, the pairings the nodes compute agree too.

Where rosters disagree, judgements go wrong, and going and leaving do not cost the same when they are wrong. A wrong arrival usually means two nodes went to the same shard; the one with the larger number becomes a spare again and only time is lost, so a node may go on its roster alone. A wrong departure may leave the old shard empty, to be filled once more, so the condition for leaving is stricter: after choosing its target, a node asks a node with a smaller number on its old shard, and leaves only on that node's direct answer that it is there.

![Ten shards after a strike, spares moving to the empty shards; the question and answer before leaving.](figures/refill.svg)

*Figure 2: Left, spares moving to empty shards; the dashed line is one needless move caused by a lagging roster. Right, the question asked before leaving.*

See [`protocol/membership.md`](../protocol/membership.md).

### Rebuilding state

A node that takes over usually has the target shard's weights in storage already. What it lacks is the KV cache, the state the shard has accumulated over the steps so far. Yith rebuilds it from a log and snapshots.

Every node writes each step's inputs and sums to storage; this is the log. The node taking over replays the logged steps locally, one after another, at about 0.1 seconds a step. Computing a step for the first time takes 6.6 seconds, because the data passes through all 20 stages and crosses the network many times.

With the log alone, the time to replay grows with the request and exceeds three minutes after 2000 steps. So the node serving a shard saves a snapshot of the KV cache every 128 steps, and the other nodes that store the shard's weights each fetch a copy, together with the log needed to install it. The node taking over installs the latest snapshot and replays the steps after it.

![The pause after a shard loses all its nodes, against the steps already completed.](figures/pause.svg)

*Figure 3: The pause after a shard loses all its nodes, against the number of steps the request had completed, computed from the formulas. With both the log and snapshots the pause does not grow with the request, except when the node taking over must first pull the weights (the upper edge of the light area).*

During the rebuilding the other nodes wait at the step they have reached, and all completed work is kept. By the formulas, over a request of 2048 steps the pause caused by a shard losing all its nodes averages 15.5 seconds; keeping only the output tokens and having all nodes recompute, it averages 114 seconds.

The request, too, is stored on the nodes. The request and the tokens generated so far are written to every node's storage, and nodes fill each other's gaps as they exchange information. Once 33 nodes have confirmed storing it, the request is accepted; from then on the computation does not need the client online, and a returning client can fetch the result from any node.

See [`protocol/recovery.md`](../protocol/recovery.md) and [`protocol/requests.md`](../protocol/requests.md).

## The course of one strike

Take 1600 nodes losing three quarters of their number, with the strike falling while token 1000 is being generated. The numbers below come from the formulas.

1. The strike leaves about 75 shards with no node. The 400 surviving nodes are spread over the other 245 shards, and 155 of them are spares. The current step stops at the first sum that lacks a partial sum.
2. About 4 seconds later every node's roster shows the same 1200 nodes as failed, and each node computes the pairing for itself.
3. 75 spares each settle on a target, ask a node on their old shard and get its answer, and start moving within 0.25 seconds.
4. The nodes taking over read the weights in from local storage, which takes 5.3 seconds.
5. They install the snapshot of step 896 and replay the 104 steps after it, which takes 10 to 13 seconds.
6. When the last of them is ready, the stopped sum completes, and token 1000 comes out about 23 seconds after the strike.

This is the case in which every node taking over has its target shard's weights in storage. In about four in ten strikes of this size some node lacks them and has to pull them from other nodes first, and the pause is longer.

The experiments use 1600 nodes with k = 5. In simulation, half of the nodes, three quarters, and every spare were destroyed at random, 173 runs in all; every request completed and every token was correct. On real processes there was one strike of each of the three sizes and one run without a fault for comparison; all 240 tokens were correct.

![Left: tokens produced over time under strikes of three sizes. Right: probability of completing against the share of nodes lost.](figures/strike.svg)

*Figure 4: Left, the progress of the same request on 1600 real processes under strikes of three sizes; the seconds marked are the interval between the tokens before and after the strike. Right, for k = 5, the probability of completing against the share of nodes lost, for each way of recovering; line 6 is Yith.*

| Pause | Half lost | Three quarters lost | Every spare lost |
|---|---|---|---|
| Formulas, a strike in a short request, median | 18 s | 19 s | 29 s |
| Simulation, one strike in a short request | 18 s | 37 s | 45 s |
| Real processes, the same strike | 17 s | 37 s | 46 s |

The pause in the table is the interval between the tokens before and after the strike. Its length depends mostly on whether some node taking over has to pull weights: with half of the nodes lost none does, with every spare lost one always does, and with three quarters lost most strikes need no pull, while the one in the table did. Where weights are pulled, the formulas give only a lower bound.

## Verification

More than a thousand nodes may fail at any moment, and messages may be lost, duplicated or late; the orders in which events can happen far exceed what tests can cover. The project checks the same protocol in four ways, each aimed at a different question.

| Method | What it checks | Scale |
|---|---|---|
| Specifications and proof | Whether the rules themselves have holes | Specifications up to 6 nodes; the proof any number |
| Mathematical model | What each quantity should be | Any scale |
| Simulator | How the protocol's code behaves under large failures | Up to 1600 nodes |
| Emulator | What real processes computing the real model produce | Up to 1600 nodes |

See [`verification/overview.md`](../verification/overview.md).

### Specifications, proof and the mathematical model

The specifications are written in TLA⁺. The protocol is divided into 18 small models, each of which defines part of the rules formally: the states the system has, the actions a node may take and under what conditions, the faults that may occur, and the properties that must hold always or eventually, such as "with no new failure, a move never empties a shard" and "a result that keeps being asked for is eventually obtained". The model checker goes through every order of events for a small number of nodes and checks each property.

This turned up several rules that looked reasonable and were wrong. One let a node leave on an earlier answer from another node of its shard; a strike can destroy the target shard and that answering node together, and the old shard is left empty. This is why the question must be asked after the target is chosen. To confirm that the checking itself works, 146 of the 322 configurations break a rule on purpose, and each must fail on a property named in advance.

Model checking covers only a few nodes; extending the result to any scale rests on a proof on paper. It shows two things: the moves come to an end, and when they do every shard has a node; and the earliest unfinished step can always be finished, because each result it needs is either in the log of some surviving node or can be computed again. The proof assumes that failures have stopped and that surviving nodes are no longer misjudged, cites five low-level properties that the specifications check, and has not been checked by machine.

The mathematical model is a set of formulas kept as code. It covers the probability that a request completes after a strike, the time of a token, a node's memory and traffic, the time of each phase of recovery, and the probability that a surviving node is misjudged as failed. The formulas give the range for several key parameters. A failure timeout that is too short has surviving nodes judged failed, and one that is too long makes every recovery wait longer; for 1600 nodes the formulas give a range of 3.7 to 5.3 seconds, and the experiments use 4. The snapshot interval and the number of shards a node stores were arrived at the same way.

The formulas also predict the experiments: the expected value is computed before the measurement, and a disagreement means some factor is not yet understood. For the time of a token the formulas and the simulation differ by less than 1%, and real processes take two to three percent longer than the formulas. For a recovery that pulls weights the formulas give only a lower bound, because they assume each node pulls from a different node, while in fact nodes crowd onto a few.

See [`spec/README.md`](../../spec/README.md), [`design/proof.md`](../design/proof.md) and [`design/formulas.md`](../design/formulas.md).

### The simulator and the emulator

The protocol is implemented as a C++ library of about 20,000 lines. It does no input or output, reads no clock and runs on one thread, so the same sequence of events always produces the same behaviour. The simulator and the emulator link the same library, and so check the same code.

The simulator runs the protocol's code in one process in virtual time, with the network, the processor and the storage modelled to the given specification. It does not compute the real model: each intermediate result is replaced by a hash of its inputs, so a wrong, missing or stale input gives a different result. It can fail any set of nodes at any moment, and repeat this many times.

The simulator has an independent checker. It knows the true state of every node, uses none of the protocol's own judgements, and reports a wrong token, a completed step taken back, a shard emptied by a move, or a request that stalls without cause. Simulation at scale also shows things that small scales do not: nodes learn of failures at different moments, so the moves after a strike can outnumber the empty shards, and 3 of the 173 simulations above had 1 or 2 moves more.

The emulator starts one real process per node, each with its own network namespace and memory limit, and links limited to the given bandwidth, delay and loss. Together the processes compute the real model, and every token is compared bit for bit with a single process's result. A host with 64 threads cannot run more than a thousand nodes at full speed, so the whole system is slowed by a fixed factor, 6 for 1600 nodes.

The real model exposed a problem that simulation could not find. The prompt is computed 8 tokens to a step, and the result differs in its bits from computing it token by token. Which tokens fall into one step is therefore part of the request, and all nodes must divide the steps the same way.

See [`verification/simulator.md`](../verification/simulator.md), [`verification/emulator.md`](../verification/emulator.md) and [`verification/playback.md`](../verification/playback.md).

## Cost and limitations

The cost is mainly speed. By the formulas a token takes 6.6 seconds: 3.9 with data in flight, 1.4 computing, 1.0 sending, and 0.3 for the protocol and retransmission; on real processes 6.7 seconds were measured. With tensor parallelism the data crosses the network about 165 times in sequence for each token, and this is where most of the time goes. A request of 2048 tokens takes about 3.7 hours. More spares add no speed but add traffic: 1600 nodes completing such a request send about 3.2 TB in all, about 1.9 TB of it copies of snapshots and logs.

The design suits an environment where no node can run the model alone and no node is reliable enough. Given one reliable machine, letting it coordinate the others is simpler; given one machine that can store the whole model and read it quickly, running the model on it alone is usually faster.

The project's present limitations:

- Only inference is implemented, not an agent that acts on its own.
- All experiments were done on one host; nothing has been deployed on real, scattered devices.
- Strikes are simulated by choosing nodes at random. An attacker who knows the layout and destroys the 160 nodes that store the same group of weights stops the request.
- Lost replicas are not replaced. Once the spares are used up, losing one more node pauses the request until some node returns.
- A surviving node may still be misjudged as failed, more easily after many nodes have failed. A misjudgement causes needless moves and waiting and does not affect the output.
- When nodes keep leaving and returning, the proof above no longer applies; the request slows down and, in severe cases, stalls.
- The system handles one request at a time.

Unlike in the original setting, all nodes belong to one operator, who can stop the whole system at any time. The protocol guards against faults; it does not limit the operator's control.

To run the simulator, the specifications and the formulas, see [`running.md`](../running.md).
