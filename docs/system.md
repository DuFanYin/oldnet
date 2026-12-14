# The system

This system runs one large language model, Qwen4-35B-A3B (35 billion parameters, 20 GiB quantized), on many small computers at once, using only their CPUs. Each computer is a **node**, and none of them matters on its own: any node can crash, pause, come back, or lose its network, and the model keeps answering. Every token it produces is exactly the same, bit for bit, as the token one big machine would produce.

This page gives the big picture and a map of the code. Two pages go deeper:

- [compute.md](compute.md): how the nodes divide the model's computation between them.
- [protocol.md](protocol.md): how the nodes and clients keep going when nodes fail.

## Roles

### Stages and shards

The model is cut two ways.

- **By depth, into stages.** The model's layers are divided into G consecutive groups called **stages**. Stage 0 holds the first layers, and the last stage holds the final ones.
- **By width, into shards.** Within a stage, every layer is split P ways. Each part is a **shard**, so shard (g, k) holds part k of every layer in stage g. The number k is the shard's **rank** in its stage.

A run therefore has S = G × P shards, numbered q = g × P + k. The layout used most is 14 × 16, which gives 224 shards. With P = 1 nothing is split, and the stages simply form a pipeline.

Besides its layers, every shard holds a slice of the **output head**, the final layer that turns the model's last hidden state into a score for each word of the vocabulary.

### Nodes

A node always works on exactly one shard.

- **Home shard.** At the start, node n works on shard n mod S, its home shard. It only moves to another shard when a client assigns it there.
- **Replicas.** Several nodes can work on the same shard. These are the shard's replicas, and all of them compute every step. None of them leads. If one fails, the others carry on.
- **Storage.** Each node has storage that survives the process. It holds a few shards (the home shard and c − 1 others, spread over different parts of the network: [domains](protocol.md#domains)), plus **checkpoints**: saved copies of requests' states. A node loads a shard from its storage, or fetches it over the network from a node that stores it.
- **Tables.** Two large tables (the token embeddings and the PLE layer's n-gram table) are read only a few rows at a time. They are kept by the nodes of the stage that reads them. A node of that stage without its own copy asks another node for the rows each step needs.

### Clients

Each request has a **client**. The client:

1. hands the request to stage 0;
2. pulls the generated tokens as they come;
3. regularly polls every node for its **record**, which says what the node is doing and what it holds;
4. makes the protocol's two decisions. If no node is working on some shard, the client **assigns** one. If some shard has lost the request's state, the client has the request **recomputed**.

### A token's way

Each step takes some tokens: a chunk of the prompt, or the one token generated just before.

1. Stage 0's nodes take the step's tokens.
2. Within a stage, each node computes its part of each layer. Because a layer is split across the P shards, the parts must be combined. This is an **all-reduce**: every shard sends its **partial sum**, and every node adds the P partial sums in the same order, by rank. Every node of the stage then holds exactly the same hidden state, bit for bit. A layer needs six all-reduces. The PLE layer, which mixes in the n-gram table, needs one more. With P = 1 there are none.
3. The stage hands its hidden state to every node of the next stage.
4. After the last stage, the output head picks the next token. The last stage sends the head's input to every shard. Every shard scores the words in its slice of the head and reports its best word to a partner on the last stage. One more all-reduce, among the last stage's shards, picks the best word of all. That word is the step's token: the client pulls it, and stage 0 takes it for the next step.

### Values by name

Everything nodes send each other is a **value with a name**. The name says what the value is, which stage or shard made it, and at which step. Every node computes the same bits for the same name, so a value can be taken from anyone who has it. Normally one node of a shard pushes what it computed to the nodes that need it. A node that is missing a value pulls it by name from anyone who holds it.

## Code

The C++ has four parts, each with a single concern:

| part | what it does | what it does not know |
|---|---|---|
| `model/` | computes the model on one node | anything about networks |
| `protocol/` | every rule of the distributed system | the model; it does no I/O and reads no clock |
| `runtime/` | runs the protocol and the model in real processes on a real network | |
| `simulator/` | runs a whole network in one process, with a simulated network and compute | |

Under them, `base/` has a few helpers every part uses. Beside them, `tools/` has programs that check and measure the model, and `tests/` has the tests. Includes are written from the repository's root (`"protocol/node.h"`). One `CMakeLists.txt` builds everything into `build/`, and `ctest` in `build/` runs the test programs.

### base/: helpers for every part (headers only)

| file | what |
|---|---|
| `util.h` | fatal errors (`die`) and formatted strings (`strf`) |
| `clock.h` | the monotonic clock, a thread's CPU time, sleeping |
| `device.h` | the device a node stands for: its CPU, memory, cache and storage speeds (`Device`, `Storage`) |

### model/: the model on one node

| file | what |
|---|---|
| `gguf_model` | reads the model's GGUF files and their metadata |
| `weights` | a node's weights: loaded, repacked, and sliced when layers are split |
| `tables` | the two tables read a few rows at a time, from the model's files or from another node |
| `model` | the model's hyper-parameters, loading a node's slice, adding partial sums (`reduce_partials`), a request's state on the node (`State`) |
| `graph` | the model's operations, built on ggml (the same computation as llama.cpp) |
| `runner` | runs one step (`Runner`). With split layers, a step is cut into graphs at each all-reduce |
| `built.h` | one built graph with its inputs and outputs (`Built`) |
| `graph_cache` | which graphs a `Runner` keeps for reuse between steps (`GraphCache`) |
| `pad` | makes a fast host behave like a slower device, by charging each operation the device's time and sleeping until it is due |
| `graph_sizes` | measures how much memory each graph takes, by building it without computing anything |
| `budget` | how much memory a node of a given layout needs, item by item, and how to divide the layers among the stages |

### protocol/: the distributed system's rules

[protocol.md](protocol.md) explains the rules.

| file | what |
|---|---|
| `node.h`, `node.cpp` | a node's protocol (`NodeProtocol`): its rules and the events it handles |
| `client.h`, `client.cpp` | a request's client (`ClientProtocol`): polling the nodes and the two decisions |
| `io.h` | what the protocol needs from outside: the network (`Net`), the compute (`Compute`), the storage (`Store`) |
| `request.h` | a request as a node sees it (`RequestState`) |
| `steps.cpp` | computing steps and their all-reduces |
| `values.cpp` | keeping values, pulling missing ones, and handing them to whoever pulls them |
| `order.h` | the one order in which a node picks whom to ask for something (`ask_order`) |
| `pieces.h`, `pieces.cpp` | cutting a value into datagram-sized pieces and putting it back together |
| `record.cpp` | a node's record, and how records spread |
| `directory.h`, `directory.cpp` | what a node knows of the other nodes' records (`Directory`) |
| `push.cpp` | which node of a shard pushes which values |
| `relay.h`, `relay.cpp` | asking through a third node when two nodes cannot reach each other |
| `checkpoints.cpp` | checkpoints, so a recomputed request resumes from a saved step |
| `link.h`, `link.cpp` | a node's network link and how full it is in each direction |
| `admit.cpp` | how many requests stage 0 lets into their prompt at once |
| `layout.h`, `layout.cpp` | a run's layout (`Layout`): shards, nodes, and what each node stores |
| `settings.h`, `settings.cpp` | the protocol's settings (`Settings`) |
| `request_steps.h`, `request_steps.cpp` | how a request's tokens are cut into steps |
| `msg.h`, `msg.cpp` | the messages and the values' names |
| `wire.h` | the wire format and the TCP connection's behaviour, shared by the runtime and the simulator |

### runtime/: the protocol in real processes

These build two libraries. `runtime` holds what clients need too. `node` holds what only a node needs, and it alone links the model.

| file | what |
|---|---|
| `node.cpp` | the `compute-node` program; it stops cleanly when asked, whatever it is doing |
| `client.cpp` | the `client` program: one request's client |
| `budget` | a node's memory, item by item (`Budget`); a node whose budget does not fit its device does not start |
| `compute` | the compute side: one thread per request, the all-reduces, saving and restoring states |
| `shard` | loading the node's shard, from its storage or over the network |
| `turns` | sharing the node's one CPU between steps (`Turns`) |
| `endpoint` | the process's network connections, each kept within a memory budget |
| `loop` | the single thread that runs the protocol and its network |
| `net` | sockets: TCP, UDP, multicast |
| `log` | the process's log, and the counters it reports |
| `process` | what a node's or client's process does at start and at exit |
| `store` | a node's storage: the shards it keeps and its checkpoints |
| `fetch` | fetching a shard's weights from another node |
| `rows` | asking another node for table rows, and answering such requests |
| `plan` | the plan file that every node and client of a run reads |
| `mem.h` | memory allocator settings for a node with little memory |

### simulator/: the protocol of a whole run in one process

The simulator runs every node and client of a network in one process, in virtual time, with a simulated network and a stand-in for the model. It runs the same protocol code as the real nodes. [simulation.md](simulation.md) explains it.

| file | what |
|---|---|
| `main.cpp`, `options.cpp` | the `simulate` program and its options |
| `simulation.h`, `simulation.cpp` | one simulated run: every node, client and its storage |
| `scheduler.h` | virtual time: one ordered queue of events |
| `rng.h` | random draws, all from the run's seed |
| `fake_net.h`, `fake_net.cpp` | the simulated network: links, switches, connections, and faults on them |
| `fake_compute.cpp`, `fake_model.h` | the stand-in model: a step's output is a hash of its inputs |
| `faults.cpp` | the faults given to a run |
| `run.cpp` | building a run, running it to the end, and judging it |
| `invariants.cpp`, `judge.cpp` | the checks at the end of a run |
| `suite.cpp` | the hand-written scenarios, each with its expected outcome |
| `random.cpp` | runs with faults drawn at random from a seed |
| `net_check.cpp`, `judge_check.cpp` | self-checks of the simulated network and of the judge |
| `odds.cpp` | the odds that a layout's storage still holds every shard after some of its domains are lost at once |

### tools/: programs that check and measure the model, and the host's clock

| file | what |
|---|---|
| `model_check/` | `model-check`: compares the model with llama.cpp, layer by layer and token by token |
| `dump_ref.cpp` | `dump-ref`: saves llama.cpp's reference outputs |
| `pad_bench.cpp` | `pad-bench`: runs one shard's steps at a device's speed and reports where the time and memory go |
| `model_info.cpp` | `model-info`: the model's tensors, and a node's memory budget for any layout |
| `freq_lock.sh` | locks the host's cores to one clock speed for timed runs ([emulator.md](emulator.md#cpu)) |

### tests/

| file | what |
|---|---|
| `protocol/` | `protocol-tests`: each protocol rule on given messages and records |
| `runtime_tests.cpp` | `runtime-tests`: the runtime's parts that need no model |
| `model_tests.cpp` | `model-tests`: the model's parts that need no model file |
| `test_*.py` | the Python unit tests |
| `check.sh` | the whole check of a change: build, tests, the simulator's standard outputs, lint, and optionally the model and four local runs |
| `sim_outputs.sh` | produces the simulator's 13 standard outputs. A change that keeps the protocol's behaviour must leave them byte for byte the same |

### Around it

- `src/emulator/`: the emulator that makes the host behave like many small nodes ([emulator.md](emulator.md)).
- `src/experiments/`: running the system, comparing the model with llama.cpp, and the llama.cpp baseline ([experiments.md](experiments.md)).
- `src/analysis/`: layouts, the performance model, the odds of surviving, and the figures.
