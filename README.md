# OldNet

OldNet is a research project: an inference system for a large language model, built from the start to keep running while its nodes are destroyed. The model is far larger than any one node, so it is cut into shards and spread over many small nodes. Every shard is computed by several nodes at once; one of them is enough and the others are spares. A request in progress completes, with every token bit for bit what the model would give computed in one place, as long as the surviving nodes are at least as many as the shards and still store all of the weights. There is no leader, no quorum, no lease and no special node.

The name is from *Cyberpunk 2077*. Its Old Net is an abandoned network where rogue AIs go on running on devices that nobody maintains, with no centre and no way to switch them off. OldNet takes up the engineering question in that picture: what an inference system must be for a large model to keep running in such a place, and how to build it.

| the setting | what it asks of the system |
|---|---|
| a very large model, many small devices | a node carries a very small part of the model |
| devices far apart, on a wide-area network | long delays, a narrow uplink and lost datagrams are the normal case |
| nobody maintains them, and many may fail at once | any node can be replaced, and every spare can be used |
| no centre | no coordinator, no majority, and no client that has to stay |

The project has five parts: the protocol, called Yith; its specifications in TLA+, which a model checker goes through; a mathematical model that says beforehand what survival, time, memory and recovery should be; a simulator that runs the protocol's code for a whole network in one process; and an emulator on which every node is a real process computing the real model.

## How much can be lost

How many nodes a model needs is fixed by the model and the node. Nodes beyond that number do not make a request faster. They are spares, and what spares are for is resilience. Fault tolerance as it is usually built does not turn spares into that: it depends on a controller, a majority, or a client that must stay alive, and a majority of any size stops before half the nodes are gone.

Yith depends on none of these. It needs the least that any scheme storing whole copies of the weights can need: as many nodes as there are shards, and each shard's weights still in the storage of one of them. So every spare may be lost, and how much that is follows from how many nodes are given to each shard.

| nodes for each shard | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| the share of all nodes that are spares | 50% | 66.7% | 75% | 80% |

With two nodes for a shard a majority reaches nearly as far. From three on, a majority cannot use the spares beyond half, and Yith can.

Two things are promised. Every token is bit for bit the reference's, whatever fails. And once faults stop, a request completes whenever the condition above holds. This takes for granted that all nodes compute the same bits, that nodes do not lie, that a node's storage is either intact or wholly lost, that nodes are destroyed at random and not picked, that the set of nodes is fixed, and that the requester is not lost for good.

## How Yith works

Inference can be made deterministic: the same inputs in the same order give the same bits on every node. Each value a node computes is then fixed by its name, which says the request, the step, the stage and the shard. Any surviving copy of a value serves, computing a value twice does no harm, and nothing has to be agreed on.

On that Yith builds one rule: a node moves forward on what it holds, and never on a conclusion that something is missing. A node guesses that another is gone only in order to repair, where a wrong guess costs time and nothing else.

Every node logs what its steps took and produced, so values are not lost and no node steps back. A node that lost its state, or that takes over a shard, replays from the logs, and no other node computes anything again.

No node decides for another. Each keeps a roster of who is on which shard, passed on by gossip, and works out from it whether it is the spare that should go to a shard left with no node. Nodes that work it out differently for a while cause extra moves and nothing worse.

A node that lacks a value asks whoever may hold it, by name, and asks another when one does not deliver. There are no sessions, sequence numbers or acknowledgements. The protocol has four optimizations, each with a switch, and with all of them off every request still completes with the same tokens.

The protocol is named after the Great Race of Yith, whose minds live on by moving into new bodies. Here a request lives on: when the nodes that carried it are lost, its state is made again on others.

## The instance

| | |
|---|---|
| model | Qwen4-35B-A3B at 4 bits, about 20 GiB |
| node | 200 MiB of memory, one core at 0.25 GHz, a slow storage card |
| network | 20 Mbit/s up and 100 down, 20 ms one way between any two nodes, one datagram in a thousand lost |
| layout | 20 stages of 16 shards; each shard on 1 to 5 nodes, so 320 to 1600 nodes; each node stores the weights of 32 shards |

The model is about a hundred times a node's memory, and no node holds one layer. The node is sized after a small single-board computer, but every node is an emulated process.

## How it is checked

The specifications ask whether the rules themselves have a hole: a model checker tries every order of events, faults among them, in worlds of a few nodes. The mathematical model works out what each number should be before it is measured. The simulator runs the protocol's code for the whole layout in one process, repeatably, with an oracle that knows the truth judging every run. The emulator runs a real process for each node, computing the real model with the memory, the link and the time of the device, and compares the tokens bit for bit with llama.cpp.

The protocol's code does no input or output and reads no clock, so the simulator and the real processes run the same code. No measured number is written in this repository's documents, because each changes with the program and comes out of a command.

## Limits

- It does inference and nothing more. There is no agent here. All nodes have one operator, who can stop the whole system at any time.
- Everything has run on one host. The nodes and the wide-area network are emulated, and there is no congestion control.
- There is one model, one kind of node and one layout, and every node must compute the same bits.
- It is slow. Cutting inside the layers sends a step's data across the network many times, and a token takes seconds. Spares add traffic and no speed.
- Nodes are destroyed at random, not by an adversary who knows the layout.
- Membership is fixed. Destroyed nodes are not replaced, and lost copies of the weights are made again only where a node needs them for the shard it serves.
- One request is computed at a time.
- A shard that loses all its nodes pauses the request until another node has replayed the steps since the last snapshot of its KV cache.

## The repository

| path | what | to read |
|---|---|---|
| `protocol/` | Yith, every rule of it; no I/O, no clock, no model | [`docs/README.md`](docs/README.md): the design, the rules and their reasons |
| `spec/` | the rules as TLA+ models | [`spec/README.md`](spec/README.md) |
| `formulas/` | the mathematical model | [`docs/design/formulas.md`](docs/design/formulas.md) |
| `simulator/` | a whole network in one process | [`docs/verification/simulator.md`](docs/verification/simulator.md) |
| `runtime/`, `model/`, `planning/`, `device/`, `emulator/` | the real node and requester, the model on one node, the device a node stands for, the emulated network | [`docs/verification/emulator.md`](docs/verification/emulator.md) |
| `experiments/` | runs, the programs that read a run's record, the playback page | [`docs/verification/playback.md`](docs/verification/playback.md) |
| `tests/`, `common/` | the tests and the checks of a change; what several parts share | [`docs/verification/overview.md`](docs/verification/overview.md) |

Not tracked: `third_party/llama.cpp`, `weights/` (the model's files) and `runs/` (every run's output).

## Setup and running

Everything runs inside one Docker container. In it, the simulator needs neither the model's weights nor root, and a small run takes about a second:

```bash
./build/simulate --stages 4 --shards-per-stage 4 --replication 4 --shards-per-node 4 --n-gen 12 --fault killrand:0.5@8 --events runs/small.events
uv run -m experiments.record.verdict runs/small.events    # whether it passed, rule by rule
```

[`docs/running.md`](docs/running.md) has the setup and every other command.

## License

Apache License 2.0: see [LICENSE](LICENSE). The code under `third_party/` keeps the licenses it came with.
