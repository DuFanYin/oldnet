# The system

The system runs Qwen4-35B-A3B Q4_K_M (35B parameters, 20 GiB) over many small nodes, CPU only, so that no node matters: any can die, stop, come back or be cut off with its switch, and the model goes on answering, every token the same as on one machine. This page is the whole of it and a map of the code; [compute.md](compute.md) is how a node computes its shard, [protocol.md](protocol.md) how the nodes and clients survive faults.

## Roles

- **Shards.** The model is laid out as G stages of P shards: stage g holds a range of layers, and shard (g, k) holds rank k's slice of every layer of that range (with P = 1, the whole layers: a pipeline); the last stage's shards also hold rows of the output head. A run has S = G × P shards, numbered q = g × P + k.
- **Nodes.** Every node is always on one shard: at the start its home shard (node n's is n mod S), later another only when a client assigns it. The nodes on a shard are its replicas, and every one of them computes every step: none is first among them. A node's storage holds a few shards (at the start its home shard and the next c − 1) and checkpoints of requests' states; a node loads a shard from its storage, or fetches it first from a node that stores it.
- **Clients.** A request has a client. It hands the request to stage 0, pulls the tokens, polls every node for its record every poll period, and makes the protocol's two decisions: it assigns a node to a shard no node is on, and recomputes the request when a shard has no usable state of it.
- **A token's way.** Stage 0's nodes take a step's tokens (a chunk of the prompt, or the token before). Each layer has two all-reduces: every shard of the stage gives its partial sum, and every node adds the stage's partial sums in rank order, so every node of the stage ends the step with the same hidden state, bit for bit. The stage hands the hidden state on to the next stage's nodes. In the last stage each shard's best token of its rows of the head is its partial sum at one more all-reduce, and the best of them is the step's token, which stage 0 takes for the next step and the client pulls.
- **Values by name.** Everything the nodes exchange is a value with a name: what it is, the stage or shard it is made on, the step. The same name is the same bits whoever computed it, so a value is taken from anyone who has it. One node of a shard pushes what it computes to the nodes that need it; a node that lacks a value pulls it by name.

## Code

The C++ is four parts. `model/` is the model on one node and knows nothing of networks. `protocol/` is every rule of the distributed system and knows nothing of the model: it does no I/O and reads no clock. `runtime/` puts the two together in real processes on a real network; `simulation/` runs the protocol of a whole run in one process with a made-up network and made-up compute. Includes are written from the repository's root (`"protocol/node.h"`); one `CMakeLists.txt` at the root builds everything into `build/`, and `ctest` in `build/` runs `protocol-tests`, `runtime-tests` and `simulation-suite`.

### model/: the model on one node

| file | what |
|---|---|
| `util.h` | fatal errors, formatted strings, clocks |
| `gguf_model` | GGUF files and their metadata |
| `weights` | a node's tensors: mapped, in its own memory, repacked; its slice of each with split layers |
| `tables` | the tables a step reads a few rows of (the token embeddings, the PLE n-gram table): not weights; the rows a step reads, as floats, from a `RowSource` (the model's files: `FileRows`) |
| `model` | hyper-parameters, loading a node's slice (`Slice`), a request's state on the node's layers (`State`: saved and loaded whole, for a snapshot or a checkpoint) |
| `graph` | the model's ops on ggml (llama.cpp's graph for this model) |
| `runner` | one step (`Runner`): one graph, or three per layer cut at the all-reduces, whose partial sums go through an `Exchange`; the graphs of a step followed by one of as many tokens kept (decode steps, a prompt's chunks of one length), within a cap |
| `pad` | emulating a slower CPU |
| `info.cpp` | program `model-info`: the model's tensors (`--info`), the bytes each layer reads and stores (`--costs`, for `analysis/layouts.py`) |
| `check/` | program `model-check`: the model against llama.cpp's tensors and tokens, layer by layer, split in one process; program `dump-ref`: llama.cpp's reference outputs |

### protocol/: the distributed system's rules

| file | what |
|---|---|
| `node.h` | a node's protocol (`NodeProtocol`): its rules R1-R6, the features, what it asks of the network (`Net`), the compute side (`Compute`) and the storage (`Store`) |
| `node.cpp` | the events, the attempt (R6) |
| `steps.cpp` | steps (R2): computing, the all-reduces, the steps in flight; the whole state given to a node of the same shard |
| `values.cpp` | values kept (R3), pulled by name (R4), given to whoever pulls them |
| `record.cpp` | a node's record (R1, R5), the anti-entropy of its directory, the node's side of an assignment |
| `directory.h`, `directory.cpp` | a node's directory of the others' records (`Directory`): whom it asks and tells, the nodes ready on each shard kept by shard |
| `push.cpp` | the push feature, rule L |
| `relay.cpp` | the relay feature: asking through a third node |
| `checkpoints.cpp` | checkpoints: a request recomputed goes on from a step every shard has a checkpoint of |
| `admit.cpp` | how many requests a node of stage 0 has in their prompt at once (`n_pre`) |
| `client.h`, `client.cpp` | a request's client (`ClientProtocol`): its rules R7-R10, the two decisions |
| `layout.h`, `layout.cpp` | what the protocol knows of a run (`Layout`): shards, nodes, stored shards, access switches; the settings (`Settings`); a request's division into steps |
| `msg.h`, `msg.cpp` | the messages and the values' names, packed |
| `wire.h` | the wire format: a 64-byte header and data |

### runtime/: the protocol in real processes

| file | what |
|---|---|
| `node.cpp` | program `compute-node`: a node's protocol, its compute side, its storage, its network |
| `client.cpp` | program `client`: one request's client |
| `compute` | the compute side on the model: a thread per request, the all-reduces and their sum, snapshots, restores |
| `shard` | the node's shard: read (fetched first if its storage does not hold it) on a thread of its own, held under the CPU, taken in turn (`Turns`) |
| `endpoint` | a process's network for the protocol: a TCP connection to each peer, which goes as the simulation's; UDP; multicast to its stage; what waits to go out within a budget, what comes in handled as it is read |
| `loop` | the one thread that runs the protocol and its network: an epoll of its sockets, timers, functions other threads post and signals; the sockets read and written by coroutines |
| `net` | sockets: TCP, UDP, multicast |
| `log` | the process's log, from any thread, written at once |
| `process` | what a node's or a client's process does first (signals to its loop, file descriptors) and last |
| `store` | a node's storage, which outlives its process: its incarnation, the shards it stores, checkpoints |
| `fetch` | fetching a shard from a node whose storage holds it |
| `plan` | the plan file every node and client of a run reads (`experiments/run/` writes it) |
| `mem.h` | glibc's malloc tuned for a node with little memory |

### simulation/: the protocol of a whole run in one process

| file | what |
|---|---|
| `main.cpp` | program `simulate`; its usage |
| `options.cpp` | its options |
| `world.h`, `world.cpp` | the world: every node's protocol, the clients, virtual time, one queue of events |
| `fake_net.cpp` | the made-up network: links, switches, connections, datagrams, faults on them |
| `fake_compute.cpp`, `fake_model.h` | the made-up compute side and model: a step gives a hash of what went in |
| `faults.cpp` | the faults a run is given |
| `run.cpp` | a run built, run until it settles, judged, its line of results |
| `invariants.cpp` | the reference request computed in one place, the checks at a run's end |
| `judge.cpp` | the simulation's own judge of a shard's chain of states |
| `suite.cpp` | the scenarios (`--suite`), each with its prediction |
| `random.cpp` | runs with faults drawn from the seed (`--random`) |

### tests/

`protocol_tests.cpp` (program `protocol-tests`): the protocol's rules one by one on given messages and records. `runtime_tests.cpp` (program `runtime-tests`): fetching a shard and a node's storage of checkpoints.

### Around it

- `emulator/`: the emulator the nodes run on ([emulator.md](emulator.md)); `emulator/validate/`: how faithful it is.
- `experiments/`: runs of the runtime on this host or on the emulator, the model against llama.cpp, the llama.cpp baseline ([experiments.md](experiments.md)).
- `analysis/`: layouts, the performance model, the odds of surviving, the first phase's analysis and the figures.
