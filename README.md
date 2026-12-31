# OldNet

**OldNet** is a research project: an inference system for a large language model, built from the start to keep running while its nodes are destroyed. The model is far larger than any one node, so it is cut into shards and spread over many small nodes. Every shard is computed by several nodes at once: one of them is enough, and the others are spares. A request in progress completes, with every token bit for bit what the model computed in one place would give, as long as the surviving nodes are at least as many as the shards and still store all of the weights. There is no leader, no quorum, no lease and no special node.

The name is from *Cyberpunk 2077*. Its Old Net is an abandoned network where rogue AIs go on running on devices that nobody maintains, with no centre and no way to switch them off. OldNet takes up the engineering question in that picture: what an inference system must be for a large model to keep running in such a place, and how to build it.

| the setting | what it asks of the system |
|---|---|
| a very large model, many small devices | a node carries a very small part of the model |
| devices far apart, on a wide-area network | long delays, a narrow uplink and lost datagrams are the normal case |
| nobody maintains them, and many may fail at once | any node can be replaced, and every spare can be used |
| no centre | no coordinator, no majority, and no client that has to stay |

The project has five parts:

- **Yith**, the protocol: every rule by which the nodes compute a request together and take the places of those that are lost (`protocol/`);
- its specifications in TLA+, which a model checker goes through (`spec/`);
- a mathematical model, which says beforehand what survival, time, memory and recovery should be (`formulas/`);
- a simulator, which runs the protocol's code for a whole network in one process (`simulator/`);
- an emulator, on which every node is a real process that computes the real model (`emulator/`, `runtime/`, `model/`).

OldNet is a research prototype. It does inference and nothing more, and everything in it has run on one host.

## How much can be lost

How many nodes a model needs is fixed by the model and the node. Nodes beyond that number do not make a request faster: they are spares, and what spares are for is resilience. Fault tolerance as it is usually built does not turn spares into that. It depends on a controller, a majority, or a client that must stay alive, and a majority of any size stops before half the nodes are gone.

Yith depends on none of these. It needs the least that any scheme storing whole copies of the weights can need: as many nodes as there are shards, and each shard's weights still in the storage of one of them. So every spare may be lost, and how much that is follows from how many nodes are given to each shard:

| nodes for each shard | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| the share of all nodes that are spares | 50% | 66.7% | 75% | 80% |

With two nodes for a shard a majority reaches nearly as far. From three on, a majority cannot use the spares beyond half, and Yith can.

Two things are promised. **Right**: every token is bit for bit the reference's, whatever fails. **Complete**: once faults stop, a request completes whenever the condition above holds.

This takes for granted that all nodes compute the same bits (one kind of processor, one program), that nodes do not lie, that a node's storage is either intact or wholly lost, that nodes are destroyed at random and not picked, that the set of nodes is fixed, and that the requester, which is outside the nodes, is not lost for good.

## How Yith works

Inference can be made deterministic: the same inputs in the same order give the same bits on every node. Each value that a node computes is then fixed, bit for bit, by its name: which request, which step, which stage, which shard. Any surviving copy of a value serves, computing a value twice does no harm, and nothing has to be agreed on.

Yith builds on that:

- **A node moves forward only on what it holds.** It guesses that another node is gone only to repair, where a wrong guess costs time and nothing else.
- **Values are kept, so no node steps back.** Each node logs what its steps took and produced. A node that lost its state, or that takes over a shard, replays from the logs, and no other node computes anything again.
- **No node decides for another.** Every node keeps a roster of who is on which shard, passed on by gossip, and works out from it whether it is the spare that goes to a shard left with no node. Nodes that work it out differently for a while cause extra moves and nothing worse.
- **Values are pulled by name.** A node asks whoever may hold what it lacks, and asks another when one does not deliver. There are no sessions, sequence numbers or acknowledgements.
- **Optimizations only save time.** There are four, each with a switch, and with all of them off every request still completes with the same tokens.

The protocol is named after the Great Race of Yith, whose minds live on by moving into new bodies. Here a request lives on: when the nodes that carried it are lost, its state is made again on others.

## The instance

| | |
|---|---|
| model | Qwen4-35B-A3B at 4 bits (Q4_K_M), about 20 GiB |
| node | 200 MiB of memory, one core at 0.25 GHz, 0.5 GB/s of memory bandwidth, a slow storage card (`duo256m` in `device/spec.h`) |
| network | wide-area: 20 Mbit/s up and 100 down, 20 ms one way between any two nodes, one datagram in a thousand lost |
| layout | 20 stages of 16 shards, 320 shards; each shard on 1 to 5 nodes, so 320 to 1600 nodes; each node stores the weights of 32 shards |

The model is about a hundred times a node's memory, and no node holds one layer. The node is sized after a small single-board computer, but every node is an emulated process.

## How it is checked

One protocol is examined in four ways, each for a question that the others cannot answer.

| | what it examines | at what size |
|---|---|---|
| **specifications** ([`spec/`](spec/README.md)) | whether the rules themselves have a hole: TLA+ models, in which a model checker tries every order of events, faults among them | a few nodes |
| **the mathematical model** (`formulas/`) | what each number should be, worked out before it is measured | any size |
| **the simulator** (`simulator/`) | what the protocol's code does when many nodes fail, repeatably, with an oracle that knows the truth judging every run | the whole layout, 1600 nodes, in one process |
| **the emulator** (`emulator/`, `runtime/`) | whether real processes computing the real model give the right bits, each node with the memory, the link and the time of the device | a process for each node, all slowed down alike when many share the host |

The protocol's code does no input or output and reads no clock, so the simulator and the real processes run the same code. No measured number is written in this repository's documents: each changes with the program, and comes out of a command.

## Limits

- **Inference only.** There is no agent here, and nothing that acts by itself. All nodes have one operator, who can stop the whole system at any time: the protocol withstands failures, and does not limit the operator.
- **One host.** The nodes and the wide-area network are emulated. Nothing has run on separate machines or on a real network, and there is no congestion control.
- **One instance.** One model, one kind of node, one layout, and every node must compute the same bits. Any other shape has been in simulation only.
- **Slow.** Cutting inside the layers sends a step's data across the network many times, and a token takes seconds. Spares add traffic and no speed.
- **Random loss.** Nodes are destroyed at random, not by an adversary who knows the layout and picks every node that stores one shard.
- **Fixed membership.** Destroyed nodes are not replaced, and lost copies of the weights are made again only where a node needs them for the shard it serves or was assigned. Every node knows every node.
- **One request at a time.** Requests wait their turn.
- **Long requests.** A shard that loses all its nodes pauses the request until another node has replayed the steps since the last snapshot of its KV cache. A stage that loses all its nodes makes again every step after the latest snapshot that nodes elsewhere had copied, or all of its steps if there is none.

## The repository

| path | what |
|---|---|
| `docs/` | the documents: the design, and what stands around the protocol |
| `protocol/` | C++: Yith, every rule of it; no I/O, no clock, no model |
| `spec/` | TLA+: the protocol's rules in models that are checked through |
| `formulas/` | Python and C++: the mathematical model of survival, time, memory and recovery |
| `simulator/` | C++: a whole network in one process |
| `runtime/`, `model/`, `planning/` | C++: the real node and requester; the model on one node, on llama.cpp's ggml; how the layers are divided and what a node's memory holds |
| `device/` | C++: the small computer that a node stands for, and how a node is charged its time |
| `emulator/` | Python and C: the emulated nodes and network |
| `experiments/` | Python and C++: runs of the system, the programs that read a run's record, the playback page |
| `tests/`, `common/` | the tests and the checks of a change; what several parts share |

Not tracked: `third_party/llama.cpp`, `weights/` (the model's files) and `runs/` (every run's output).

## Reading on

| to learn | read |
|---|---|
| the design: the rules, the reasons for them, and where each is in the code | [`docs/README.md`](docs/README.md) |
| what each of the four ways of checking shows, and what none of them shows | [`docs/verification/overview.md`](docs/verification/overview.md) |
| the mathematical model: what it works out, and how it is held to the programs and to runs | [`docs/verification/formulas.md`](docs/verification/formulas.md) |
| the simulator and the emulator: what in each is real, what is made up, and how each is judged | [`docs/verification/simulator.md`](docs/verification/simulator.md), [`docs/verification/emulator.md`](docs/verification/emulator.md) |
| what a run writes, and the page that plays a run back | [`docs/verification/playback.md`](docs/verification/playback.md) |
| how to set it up and run it, and which command prints which number | [`docs/running.md`](docs/running.md) |

## Setup and running

Everything runs inside one Docker container. In it, the simulator needs neither the model's weights nor root, and a small run takes about a second:

```bash
./build/simulate --stages 4 --shards-per-stage 4 --replication 4 --shards-per-node 4 --n-gen 12 --fault killrand:0.5@8 --events runs/small.events
uv run -m experiments.record.verdict runs/small.events    # whether it passed, rule by rule
```

[`docs/running.md`](docs/running.md) has the setup and every other command.

## License

Apache License 2.0: see [LICENSE](LICENSE). The code under `third_party/` keeps the licenses it came with.
