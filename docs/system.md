# The system

The system runs Qwen4-35B-A3B Q4_K_M (35B parameters, 20 GiB) over many small nodes, CPU only, so that no node matters: any can die, stop, come back or be cut off with its switch, and the model goes on answering, every token the same as on one machine. This page is the whole of it and a map of the code; [compute.md](compute.md) is how a node computes its shard, [protocol.md](protocol.md) how the nodes and clients survive faults.

## Roles

- **Shards.** The model is laid out as G stages of P shards: stage g holds a range of layers, and shard (g, k) holds rank k's slice of every layer of that range (with P = 1, the whole layers: a pipeline); every shard also holds its rows of the output head, and the last stage's the mix that gives the head its input. A run has S = G × P shards, numbered q = g × P + k.
- **Nodes.** Every node is always on one shard: at the start its home shard (node n's is n mod S), later another only when a client assigns it. The nodes on a shard are its replicas, and every one of them computes every step: none is first among them. A node's storage holds a few shards (at the start its home shard and c − 1 more, spread over the domains: [protocol.md](protocol.md#domains)) and checkpoints of requests' states; a node loads a shard from its storage, or fetches its weights first from a node that stores it. The tables a step of stage 0 reads a few rows of stay where the layout put them: a node whose storage holds a shard of stage 0 holds them, and a node on stage 0 that does not reads each step's rows from one that does.
- **Clients.** A request has a client. It hands the request to stage 0, pulls the tokens, polls every node for its record every poll period (a node gone for it less often), and makes the protocol's two decisions: it assigns a node to a shard no node is on, and recomputes the request when a shard has no usable state of it.
- **A token's way.** Stage 0's nodes take a step's tokens (a chunk of the prompt, or the token before). Each layer has six all-reduces (of the attention's mix down's projection, of the mixer's input, after its mixer, of the FFN's mix down's projection, of the FFN's input, after its experts), and the PLE layer one more before them (its products' share and the key's sums), at more than one node a stage: every shard of the stage gives its partial sum, and every node adds the stage's partial sums in rank order, so every node of the stage ends the step with the same hidden state, bit for bit. The stage hands the hidden state on to the next stage's nodes. The last stage then gives the head its input, which each of its shards hands to the stages it is the partner of (stage g's: rank g mod P's); each shard's best token of its rows of the head goes back to its partner, which puts them after its own as its partial sum at one more all-reduce, the last stage's, and the best of them all is the step's token, which stage 0 takes for the next step and the client pulls.
- **Values by name.** Everything the nodes exchange is a value with a name: what it is, the stage or shard it is made on, the step. The same name is the same bits whoever computed it, so a value is taken from anyone who has it (a node's whole state, given to another, carries what the node has when it packs it: each copy has a name of its own). One node of a shard pushes what it computes to the nodes that need it; a node that lacks a value pulls it by name.

## Code

The C++ is four parts. `model/` is the model on one node and knows nothing of networks. `protocol/` is every rule of the distributed system and knows nothing of the model: it does no I/O and reads no clock. `runtime/` puts the two together in real processes on a real network; `simulator/` runs the protocol of a whole run in one process with a made-up network and made-up compute. Under them, `base/` has the few helpers every part uses; above them, `tools/` has the programs that check and measure the model. Includes are written from the repository's root (`"protocol/node.h"`); one `CMakeLists.txt` at the root builds everything into `build/`, and `ctest` in `build/` runs `protocol-tests`, `runtime-tests`, `model-tests`, `simulation-suite` and `simulation-net`.

### base/: helpers for every part (headers only)

| file | what |
|---|---|
| `util.h` | fatal errors (`die`), formatted strings, whole however long (`strf`, `vstrf`) |
| `clock.h` | the host's monotonic clock (`mono_ns`; the runtime calls it `now_ns`), a thread's CPU time, sleeping |
| `device.h` | the device a node stands for, as its time is charged (`Device`: its CPU, memory and cache; `Storage`: its storage's rate and latency), from the plan |

### model/: the model on one node

| file | what |
|---|---|
| `gguf_model` | GGUF files and their metadata |
| `weights` | a node's tensors: mapped, in its own memory, repacked; its slice of each with split layers; where each goes without reading it (`placed`: the kinds of a layout's weights); a read that stops when told |
| `tables` | the tables a step reads a few rows of (the token embeddings, the PLE n-gram table): not weights; the rows a step reads, as stored, from a `RowSource` (the model's files: `FileRows`; another node's, asked: `runtime/rows.h`), and as floats |
| `model` | hyper-parameters, loading a node's slice (`Slice`), an all-reduce's sum (`reduce_partials`), a request's state on the node's layers (`State`: saved and loaded whole, for a snapshot or a checkpoint) |
| `graph` | the model's ops on ggml (llama.cpp's graph for this model) |
| `runner` | one step (`Runner`): one graph, or seven per layer cut at the all-reduces and the router's choice, whose partial sums go through an `Exchange`; every graph placed by its scratch's allocator, a kept one then in a buffer of its own; with `Sizing`, every graph of a step built and sized, nothing computed |
| `built.h` | a step's graph with its inputs and outputs (`Built`), and what builds it (`Builder`) |
| `graph_cache` | the graphs a `Runner` keeps (`GraphCache`): those of a step followed by one of as many tokens (decode steps, a prompt's chunks of one length), of each state's latest shape, within a cap; bookkeeping alone, on the graphs' sizes |
| `pad` | emulating a slower device: its CPU, memory and storage time charged, each op as long as its slowest resource (products by a table of the host's cost, the plan's `products` lines made once for the run, the cache by reuse), and slept until due |
| `graph_sizes` | what a node's graphs take, measured: each graph a step builds, built as the step builds it by a `Runner` sizing graphs on the model's metadata alone (`Model::describe`, `Sizing`) and sized by ggml's allocator, for every kind and shape of step near the longest context (`graph_tables`), and the head's rows' graph (`head_graph_bytes`) |
| `budget` | what a node of a layout holds of the model, by layer (`ModelCosts`: weights, state, the loader's buffers, what a token reads, the tables stored, the values' sizes, the graphs as `graph_sizes` measures them), the graphs a node keeps at most (`graphs_kept`, at most the cap), a step's scratch and the page tables, and the division of the layers among the stages by it (`divide_layers`: of the divisions that fit a node's memory the fastest at a prompt, its slowest stage's pace at a chunk, a stage's pace the all-reduces it waits at; with no memory given, of the lightest) |

### protocol/: the distributed system's rules

| file | what |
|---|---|
| `node.h` | a node's protocol (`NodeProtocol`): its rules R1-R6, the features |
| `io.h` | what the protocol asks of its surroundings: the network (`Net`), the compute side (`Compute`) and the storage (`Store`); the order in which a node's steps take its CPU (`step_claim`) |
| `request.h` | a request as a node has it (`RequestState`): its state, the values and tokens it keeps, what it waits for |
| `node.cpp` | the events, the attempt (R6) |
| `steps.cpp` | steps (R2): computing, the all-reduces, the steps in flight; the whole state given to a node of the same shard |
| `values.cpp` | values kept (R3), pulled by name and by piece (R4), given to whoever pulls them |
| `order.h` | the one order in which an endpoint takes others for a thing (`ask_order`): whom to pull a value or a checkpoint from, whom to ask a state of, through whom a question goes |
| `pieces.h`, `pieces.cpp` | a value in pieces of a datagram: cut, put together (`Coming`), the pieces missing |
| `record.cpp` | a node's record (R1, R5), the anti-entropy of its directory, the node's side of an assignment |
| `directory.h`, `directory.cpp` | a node's directory of the others' records (`Directory`): whom it asks and tells, the nodes ready on each shard kept by shard |
| `push.cpp` | the push feature: which nodes of a shard push which kind (a slice two), rule L by its evidence's reach |
| `relay.h`, `relay.cpp` | the relay feature: asking through a third node; what an endpoint heard from another and sent it (`Contact`) |
| `checkpoints.cpp` | checkpoints: a request recomputed goes on from a step every shard has a checkpoint of |
| `link.h`, `link.cpp` | a node's link: what it is (`Link`: its rate each way and the most bytes of data a datagram carries, the network's facts, not settings) and its two ends as it reckons them (D3): its link up (`Uplink`: what it sent is on its way until it has left it; a checkpoint's or a whole state's pieces wait behind everything else it sends) and its link down (`Downlink`: what it takes of those in pieces it asks a window at a time) |
| `admit.cpp` | how many requests a node of stage 0 has in their prompt at once (`n_pre`) |
| `client.h`, `client.cpp` | a request's client (`ClientProtocol`): its rules R7-R10, the two decisions |
| `layout.h`, `layout.cpp` | the layout of a run (`Layout`): shards, nodes, each node's domain and what it stores |
| `settings.h`, `settings.cpp` | the settings (`Settings`), set by name; a setting's time on the protocol's clock (`ms_ns`) |
| `request_steps.h`, `request_steps.cpp` | a request's steps: how its tokens are cut into steps (`RequestSteps`) |
| `msg.h`, `msg.cpp` | the messages and the values' names, packed; R9's order of how far nodes are (`farther`) |
| `wire.h` | the wire format: a 64-byte header and data; a TCP connection, the runtime's and the simulation's: its times, and what sending a message does to it (`conn_send`) |

### runtime/: the protocol in real processes

Two libraries: `runtime` is what a client needs too (`net`, `log`, `loop`, `process`, `plan`, `endpoint`); `node` is a node's own (`budget`, `compute`, `shard`, `turns`, `store`, `fetch`, `rows`) and alone links the model and ggml.

| file | what |
|---|---|
| `node.cpp` | program `compute-node`: a node's protocol, its compute side, its storage, its network; asked to end (SIGINT, SIGTERM, SIGHUP) it ends whatever it is doing, a shard's read, fetch or a checkpoint's read stopping where they are, within what giving its memory back takes (a node of 9.45 GiB loaded: 0.5 s) |
| `client.cpp` | program `client`: one request's client |
| `budget` | a node's memory from the plan, item by item (`Budget`): the layers divided by `model/budget.h`, the most each item holds, the chunks of a prompt in flight what fits the plan's memory (the node's protocol keeps to them) and the UDP sockets' buffers, which must fit the device's socket limits (the plan's `socket_max`: `bufs_over` in `net.h`; a node the host's kernel does not give them does not start: `udp_bufs_short`); a node whose budget does not fit the plan's memory or the device's socket limits does not start ([compute.md](compute.md#memory)) |
| `compute` | the compute side on the model: a thread per request, the all-reduces and their sum, snapshots, restores |
| `shard` | the node's shard: read (from its storage, or fetched and read as its weights come if its storage does not hold it; on a stage that reads tables, their rows asked of the nodes that hold them if this one does not) on a thread of its own, held under the CPU; a load stops where it is when the node ends or a newer load comes, and leaves nothing a restart would take for read |
| `turns` | the node's CPU, one holder at a time, taken in turn (`Turns`): the steps of fewer tokens first, then the lower request number |
| `endpoint` | a process's network for the protocol: a TCP connection to each peer, which goes as the simulation's, at most `CONN_MAX` each way; UDP; multicast to its stage; what waits to go out and what is being read, each within a budget, what comes in handled as it is read; at `CONN_MAX` the connection in idle longest asked to end (a close alone is a process gone); a client's address, learnt from its datagrams and carried by what a node passes on from it |
| `loop` | the one thread that runs the protocol and its network: an epoll of its sockets, timers, functions other threads post and signals; the sockets read and written by coroutines |
| `net` | sockets: TCP, UDP, multicast; the UDP sockets' buffers as the kernel gives them (`udp_bufs_short`), forced no further than the device's limits |
| `log` | the process's log, from any thread, written at once, to stderr: a pipe or a socket to the system's logger (a file there waits for its file system; `experiments.run`'s `LogWriter`); a counts line (`CountsLine`): `counts`, its kind, then name=value, each count named once, where its struct is |
| `process` | what a node's or a client's process does first (signals to its loop, file descriptors) and last |
| `store` | a node's storage, which outlives its process: its incarnation, the shards it stores, checkpoints (each written whole or not at all; at the end what waits is written, a read back stops) |
| `fetch` | fetching a shard's weights from a node whose storage holds it (`SERVE_MAX` at once from a node, the others told to wait) |
| `rows` | the tables' rows a step reads (on the stages whose layers read them: `Layout::table_stages`), for a node of such a stage that does not hold its tables: a node that holds them answers `ROWS_SERVED` nodes at once at its storage's pace (`RowServer`); the asking node asks one at a time, those in its own domain first (`RemoteRows`); when none answers, the node cannot compute the shard and goes back to its home shard |
| `plan` | the plan file every node and client of a run reads (`src/experiments/run/` writes it) |
| `mem.h` | glibc's malloc tuned for a node with little memory |

### simulator/: the protocol of a whole run in one process

| file | what |
|---|---|
| `main.cpp` | program `simulate`; its usage |
| `simulate.h`, `options.cpp` | its parts; its options |
| `simulation.h`, `simulation.cpp` | a run's simulation: the hosts (every node's process, protocol, compute side, storage and power; the clients) on the fake network, in virtual time |
| `scheduler.h` | virtual time: one queue of events, in order |
| `rng.h` | the random draws, a stream for each use, each from the seed |
| `fake_net.h`, `fake_net.cpp` | the fake network: links, switches, connections, datagrams, faults on them; what it asks of the hosts (`Hosts`) |
| `fake_compute.cpp`, `fake_model.h` | the fake compute side and storage, and the fake model: a step gives a hash of what went in |
| `faults.cpp` | the faults a run is given |
| `run.cpp` | a run built, run until it settles, judged, its line of results |
| `invariants.cpp` | the reference request computed in one place, the checks at a run's end |
| `judge.cpp` | the simulation's own judge of a shard's chain of states |
| `suite.cpp` | the scenarios (`--suite`), each with its prediction |
| `random.cpp` | runs with faults drawn from the seed (`--random`) |
| `net_check.cpp` | `--check-net`: the fake network's links and its connections' repair of lost segments, on messages sent by hand |
| `judge_check.cpp` | `--check-judge`: the judge's times on simulations built and not run, each against what it is made of |
| `odds.cpp` | `--odds`: the static odds that a run's layout survives losing some of its domains at once, drawn at random (its storage only; the protocol is not run) |

### tools/: programs that check and measure the model, and the host's clock

| file | what |
|---|---|
| `model_check/` | program `model-check`: the model against llama.cpp's tensors and tokens, layer by layer, split in one process; with `--gen`, the tokens a run of nodes must give (a request cut into steps as the protocol cuts it) |
| `dump_ref.cpp` | program `dump-ref`: llama.cpp's reference outputs |
| `pad_bench.cpp` | program `pad-bench`: one shard's steps with the device's time charged; each op as it was charged (`--ops`), with the bytes it moved to and from memory (`--meter`, resctrl's counter); each graph kept after each step, its key, metadata and buffer, and after the run what the budget measures of the same graph (`--graphs`) |
| `model_info.cpp` | program `model-info`: the model's tensors (`--info`), the bytes each layer reads and stores (`--costs`, for `src/analysis/layouts.py`), a node's memory by the budget (`--budget` of a plan, `--layout` of G x P, `--layouts` of every layout, for `src/analysis/layouts.py`) |
| `freq_lock.sh` | the host's cores of an experiment locked to one clock for a timed run, and put back (run on the host as root; [emulator.md](emulator.md#cpu)) |

### tests/

| file | what |
|---|---|
| `protocol/` | program `protocol-tests`: the protocol's rules one by one on given messages and records, a file by part (`main.cpp` runs them in order, `harness.h` is what they share) |
| `runtime_tests.cpp` | program `runtime-tests`: the runtime's parts that need no model: fetching a shard, the tables' rows asked of another node, a node's storage of checkpoints, the plan file, an all-reduce's sum, the CPU's turns (`Turns`), the loop and the endpoint on the loopback (what they hold within their budgets, the connections within `CONN_MAX`, nothing lost when one is asked to end, the UDP sockets' buffers, and a size over the host's limit named) |
| `model_tests.cpp` | program `model-tests`: the model's parts that need no model file: which graphs a `Runner` keeps (`GraphCache`), the rows a step reads of the tables (`step_rows`, `ple_rows`), how the device's time is charged (`CpuPad`: the roofline, a product reading weights, storage, work outside a graph, no weights in a file mapping), the division of the layers among stages (`divide_layers`, against every division of a few layers), the graphs a node keeps (`graphs_kept`, on a table of made-up sizes: the shapes, the QSA blocks, the head, the cap), a step's scratch and the page tables, the PLE layer's convolution against llama.cpp's ops, bit for bit |
| `test_*.py` | the Python's unit tests (`uv run -m unittest discover -s tests`): `experiments.run`'s readers, report, padding and placement, the device's numbers in the plan, a node's memory by the budget, the emulator's statistics and topologies |
| `check.sh` | the whole check of a change: a build with no warning, `ctest`, the simulation's 13 standard outputs against a base's, ruff, the Python's tests, the emulator's config check; with `--model`, `model_check`; with `--local`, four runs of the runtime on this host |
| `sim_outputs.sh` | the simulation's 13 standard outputs, which a change that keeps the protocol's behaviour must leave byte for byte the same |

### Around it

- `src/emulator/`: the emulator the nodes run on ([emulator.md](emulator.md)); `src/emulator/validate/`: how faithful it is.
- `src/experiments/`: runs of the runtime on this host or on the emulator, the model against llama.cpp, the llama.cpp baseline ([experiments.md](experiments.md)).
- `src/analysis/`: layouts, the performance model, the odds of surviving, the first phase's analysis and the figures.
