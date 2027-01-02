# OldNet

OldNet is a distributed inference system that runs one large model across many small devices. When a large part of them is destroyed at once, the request in progress is still computed to its end, bit for bit the same, as long as the remaining devices can hold one copy of the model.

The name is from *Cyberpunk 2077*. Its Old Net is an abandoned network where rogue AIs go on running on devices that nobody maintains, with no centre and no way to switch them off. OldNet takes up the engineering question in that picture: what an inference system must be for a large model to keep running in such a place. It is a research project, and everything in it has run on one host, with the devices emulated.

<p align="center">
  <img src="docs/articles/figures/strike.svg" alt="Left: tokens produced over time under strikes of three sizes. Right: probability of completing against the share of nodes lost." width="860">
</p>

<p align="center"><em>Left: one request on 1600 real processes, with half of the nodes, three quarters of them, or every spare destroyed 99 seconds in. Right: the probability that a request completes against the share of nodes destroyed, with five nodes on a shard, for several ways of recovering; line 6 is OldNet's protocol.</em></p>

The article [OldNet: Distributed Inference Designed to Survive Mass Node Failure](https://dufanyin.dev/teach-me/OldNet/Distributed-Inference-Designed-to-Survive-Mass-Node-Failure) gives the whole of it in one piece: the problem, the protocol, one strike from start to end, and how it is checked.

## How much can be lost

The model is far larger than any one node, so it is cut into shards, and every shard is computed by several nodes at once. One of them is enough and the others are spares. Fault tolerance as it is usually built cannot use all of them: it depends on a controller, a majority, or a client that must stay alive, and a majority of any size stops before half the nodes are gone.

Yith, the protocol, depends on none of these. It needs the least that any scheme storing whole copies of the weights can need: as many nodes as there are shards, and each shard's weights still in the storage of one of them. So every spare may be lost, and how much that is follows from how many nodes are given to each shard.

| nodes for each shard | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| the share of all nodes that are spares | 50% | 66.7% | 75% | 80% |

With two nodes for a shard a majority reaches nearly as far. From three on, a majority cannot use the spares beyond half, and Yith can.

Two things are promised. Every token is bit for bit the reference's, whatever fails. And once faults stop, a request completes whenever the condition above holds. This takes for granted that all nodes compute the same bits, that nodes do not lie, that a node's storage is either intact or wholly lost, that nodes are destroyed at random and not picked, that the set of nodes is fixed, and that the requester is not lost for good.

## How Yith works

Inference can be made deterministic: the same inputs in the same order give the same bits on every node. Each value a node computes is then fixed by its name, which says the request, the step, the stage and the shard. Any surviving copy of a value serves, computing a value twice does no harm, and nothing has to be agreed on. A node moves forward on what it holds, and guesses that another node is gone only in order to repair, where a wrong guess costs time and nothing else.

No node decides for another. Each keeps a roster of who is on which shard, passed on by gossip, and works out from it whether it is the spare that should go to a shard left with no node. Every node logs what its steps took and produced and keeps snapshots of its state, so a node that takes over a shard makes the state again from them, and no other node computes anything again. The request is stored on the nodes too, and the requester may leave and come back for the answer.

The rules are checked in four ways: specifications in TLA+ that a model checker goes through, with a proof on paper for any number of nodes; a mathematical model that says beforehand what each number should be; a simulator that runs the protocol's code for a whole network in one process; and an emulator on which every node is a real process computing the real model. The protocol's code does no input or output and reads no clock, so the simulator and the real processes run the same code.

The protocol is named after the Great Race of Yith, whose minds live on by moving into new bodies. Here a request lives on: when the nodes that carried it are lost, its state is made again on others.

## The instance

| | |
|---|---|
| model | Qwen4-35B-A3B at 4 bits, about 20 GiB |
| node | 200 MiB of memory, one core at 0.25 GHz, a slow storage card |
| network | 20 Mbit/s up and 100 down, 20 ms one way between any two nodes, one datagram in a thousand lost |
| layout | 20 stages of 16 shards; each shard on 1 to 5 nodes, so 320 to 1600 nodes; each node stores the weights of 32 shards |

The model is about a hundred times a node's memory, and no node holds one layer. The node is sized after a small single-board computer, but every node is an emulated process.

## Running it

The simulator, the specifications and the formulas need no model, no root and no large machine. From a fresh clone, with Docker:

```bash
docker build -t oldnet:26.04 - < Dockerfile
docker run -d --name oldnet --init -p 127.0.0.1:8000:8000 -v $PWD:$PWD -w $PWD oldnet:26.04 sleep infinity
docker exec oldnet sh -c 'cmake -S . -B build && cmake --build build -j'
docker exec oldnet uv sync
```

Run a simulation. This one has 64 nodes on 16 shards and destroys half of them 8 seconds in; it takes about a second and prints `ok=1` if it passed. Its output goes to `runs/`, where nothing is tracked.

```bash
docker exec oldnet ./build/simulate --stages 4 --shards-per-stage 4 --replication 4 --shards-per-node 4 \
  --n-gen 12 --fault killrand:0.5@8 --seed 1 --events runs/small.events
```

Then watch it. The playback serves the page with the runs that `runs/` holds; open http://localhost:8000/. It stays up, and a run made meanwhile is there when the page is loaded again.

```bash
docker exec -it oldnet uv run -m experiments.playback.serve
```

Without Docker the same commands do, with GCC 15, CMake and [uv](https://docs.astral.sh/uv/). [`docs/running.md`](docs/running.md) has the rest: what a run's record says of it, the specifications, the real model on real processes, and the emulator.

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

## Limits

- It does inference and nothing more. There is no agent here. All nodes have one operator, who can stop the whole system at any time.
- Everything has run on one host. The nodes and the wide-area network are emulated, and there is no congestion control.
- There is one model, one kind of node and one layout, and every node must compute the same bits.
- It is slow. Cutting inside the layers sends a step's data across the network many times, and a token takes seconds. Spares add traffic and no speed.
- Nodes are destroyed at random, not by an adversary who knows the layout.
- Membership is fixed. Destroyed nodes are not replaced, and lost copies of the weights are made again only where a node needs them for the shard it serves.
- One request is computed at a time.

## License

Apache License 2.0: see [LICENSE](LICENSE). The code under `third_party/` keeps the licenses it came with.
