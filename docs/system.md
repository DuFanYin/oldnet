# The system

swarm runs Qwen4-35B-A3B Q4_K_M (35B parameters, 20 GiB) over many small nodes, CPU only, so that no node matters: any can die, stop, come back or be cut off with its switch, and the model goes on answering, every token the same as on one machine. This page is the whole of it and a map of the code; [compute.md](compute.md) is how a node computes its share, [survival.md](survival.md) how the nodes survive faults.

## Roles

- The model is laid out over **seats**: a pipeline's ranges of layers, or split groups of P seats that each hold a share of every layer of the group's range; the last seats also hold rows of the output head. `lab/plan.py` picks the layout and writes the plan file every node reads.
- Each seat is held by its **members**: the first, its **primary**, computes; the others are hot **copies**, following the primary's state step by step. Every node's storage also holds shares of other seats, and nodes holding no seat are **idle**, ready to load one.
- The **owner**, seat 0's primary, takes a client's requests, orders group 0's steps, takes the best token of the head's rows from the last seats and pushes it to the client.
- A token's way: the owner's step goes through group 0, whose seats sum their partial results twice per layer (the **syncs**) and pass the hidden state to the same rank of the next group, and so on; the last group's seats each send their best token to the owner.
- Who holds which seat is each node's **view**: one entry per seat, changed only by a vote of that seat's voters. Detection, recovery and repairs all work through it; correctness does not depend on it (every step is deterministic, every receiver drops what it has had).

## Code

The C++ is two parts, and the dependency goes one way: `swarm/` uses `model/`, never the other way. `model/` knows nothing of networks; `swarm/` uses the model only through `Model` (load a seat's share), `State` (a sequence's state: hashed, saved, loaded), `Runner` (a step; the head's rows alone; a step packed for the copies and replayed on them) and `Exchange` (a split layer's sync, which `swarm/` implements over the network). Includes are written from the repository's root (`"model/runner.h"`); one `CMakeLists.txt` at the root builds everything into `build/`.

### model/: the model on one node

| file | what |
|---|---|
| `util.h` | fatal errors, formatted strings, clocks (both parts use it) |
| `gguf_model` | GGUF files and their metadata |
| `weights` | a node's tensors: mapped, in its own memory, repacked; a share of each with split layers |
| `model` | hyper-parameters, loading a node's part, a sequence's state (`State`) |
| `graph` | the model's ops on ggml (llama.cpp's graph for this model) |
| `runner` | one step: one graph, or three per layer cut at the syncs; decode steps' graphs kept; a step packed for the copies and replayed (`Runner`, `Exchange`) |
| `pad` | emulating a slower CPU |
| `info.cpp` | program `model-info`: the model's tensors (`--info`), the bytes each layer reads and stores (`--costs`, for `lab/plan.py`) |
| `check/` | program `swarm-check`: the model against llama.cpp's tensors and tokens, layer by layer, split in one process; program `dump-ref`: llama.cpp's reference outputs |

### swarm/: the distributed system

| file | what |
|---|---|
| `plan` | the plan file: who holds what at the start, where a seat's messages go |
| `net/wire.h` | the protocol: message types, the header, roles |
| `net/net` | TCP connections, each written by a sender thread of its own; UDP; multicast; probes |
| `net/trace` | the events every node records (`lab/analyze.py` reads them) |
| `control/view` | a node's view: per seat its entry, per node its incarnation and stored shares (pure logic) |
| `control/membership.cpp` | a seat's entry voted on (single-decree Paxos), announced, adopted; anti-entropy |
| `control/failover.cpp` | heartbeats, suspicion, probes; taking over, dropping a copy, claiming a lost seat; fencing and incarnations |
| `control/repair.cpp` | repairs in the background: hot copies added, stored shares copied again, a primary moved back to its group's switch |
| `node/node_impl.h` | a node's state, grouped by the files that use it |
| `node/node.cpp` | the main loop, the work every half beat, the two message tables, the receiver thread, sending, the seat |
| `node/shared` | what the node's threads share, each with its own lock |
| `node/steps.cpp` | a seat's sequences: admitting messages (the epoch), computing, outputs, kept messages, copies following |
| `node/sync.cpp` | split layers' partial sums: sent, kept, asked for again, summed |
| `node/owner.cpp` | the owner and its client: requests, tokens, computing a sequence again, a new owner resuming, the watchdog |
| `node/main.cpp` | program `swarm-node` |
| `client/client.cpp` | program `swarm-client` |

### Around it

- `sim/`: the emulator the nodes run on, and the faults it can make (a node's power or link, a switch, a link between switches); `sim/validate/`: how faithful it is ([emulator.md](emulator.md)).
- `lab/`: the experiments: layouts, runs, fault scenarios, checks, analysis, regression runs, the llama.cpp baseline, the performance model, the figures ([lab.md](lab.md)).
