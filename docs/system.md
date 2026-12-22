# The system

This system runs one large language model, Qwen4-35B-A3B (35 billion parameters, 20 GiB quantized), on many small computers at once, using only their CPUs. Each computer is a **node**, and none of them matters on its own: any node can crash, pause, come back, or lose its network, and the model keeps answering. Every token it produces is exactly the same, bit for bit, as the token one big machine would produce.

This page gives the big picture and a map of the code. Two pages go deeper:

- [compute.md](compute.md): how the nodes divide the model's computation between them.
- [protocol.md](protocol.md): how the nodes keep a request going when nodes fail, its coordinator among them.
- [models.md](models.md): the models every predicted number comes from, each with its formula and where it was checked.

## Roles

### Stages and shards

The model is cut two ways.

- **By depth, into stages.** The model's layers are divided into G consecutive groups called **stages**. Stage 0 holds the first layers, and the last stage holds the final ones.
- **By width, into shards.** Within a stage, every layer is split P ways. Each part is a **shard**, so shard (g, k) holds part k of every layer in stage g. The number k is the shard's **rank** in its stage.

A run therefore has S = G × P shards, numbered q = g × P + k. The layout of the wide-area network is 20 × 16, 320 shards ([compute.md](compute.md#the-budgets-of-four-layouts)); on a rack's network it was 14 × 16, 224 shards. With P = 1 nothing is split, and the stages simply form a pipeline.

Besides its layers, every shard holds a range of the rows of the **output head**, the final layer that turns the model's last hidden state into a score for each word of the vocabulary.

### Nodes

A node works on one shard, or on none while it holds the coordinator's role.

- **Home shard.** At the start, node n works on shard n mod S, its home shard. It only moves to another shard when a coordinator assigns it there.
- **Replication.** Several nodes can work on the same shard, as many as the replication factor, and all of them compute every step. None of them leads. If one fails, the others carry on.
- **Storage.** Each node has storage that survives the process. It holds a few shards (the block of at most c consecutive shards its home shard is in: [Shards](protocol.md#shards)), plus **checkpoints**: saved copies of requests' KV caches. A node loads a shard from its storage; one its storage does not hold, it first pulls into its storage of the nodes that store it, range by range.
- **Tables.** Two large tables (the token embeddings and the PLE layer's n-gram table) are read only a few rows at a time. They are kept by the nodes of the stage that reads them. A node of that stage without its own copy has each step's rows of one that has, before the step begins.

### Coordinators and requesters

The nodes have a **coordinator**. The coordinator:

1. admits the requests, as many at once as the nodes have **lanes** (one by default; [Requests at once](protocol.md#requests-at-once));
2. asks every node for its **record**, which says where the node is and what it holds, every half timeout;
3. makes the protocol's two decisions. If no node is working on some shard, the coordinator **assigns** one. If no node of some shard can progress, the coordinator has the request **recomputed**: it starts a new attempt;
4. tells every node, in what each datagram carries, each lane's request, its attempt, the low watermark (how far every shard has come) and the latest checkpoint every shard has stored.

The coordinator is a role, not a computer of its own. A node takes it on and leaves its shard for it, once another node of its shard keeps up with it. Everything the coordinator keeps is in what every node is told, so if that node fails, the next node in the order takes the role over with no handover ([protocol.md](protocol.md#the-coordinators-role)). A run of S shards therefore needs at least S + 1 nodes.

Each request also has a **requester**, outside the nodes: it tells the coordinator of the request, gives the request to every node that asks, and takes the tokens by name of the nodes that hold them. It decides nothing.

### A token's way

Each step takes some tokens: a chunk of the prompt, or the one token generated just before.

1. Stage 0's nodes take the step's tokens.
2. Within a stage, each node computes its part of each layer. Because a layer is split across the P shards, the parts must be combined. This is an **all-reduce**: every shard sends its **partial sum**, and every node adds the P partial sums in the same order, by rank. Every node of the stage then holds exactly the same hidden state, bit for bit. A layer needs two all-reduces, after the mixer and after the experts; the PLE layer, which mixes in the n-gram table, one more where its products are split, and a layer four more where its hyper-connection mixes are: each is split only where the reads it saves take longer than the all-reduces it adds, on the network of the spec the mixes not ([compute.md](compute.md#when-a-weight-is-worth-splitting)). With P = 1 there are none.
3. The stage hands its hidden state to every node of the next stage.
4. After the last stage, the output head picks the next token. The last stage sends the head's input to every shard. Every shard scores the words in its slice of the head and reports its best word to a partner on the last stage. One more all-reduce, among the last stage's shards, picks the best word of all. That word is the step's token: the requester takes it, and stage 0 takes it for the next step.

### Values by name

Everything nodes send each other is a **value with a name**. The name says what the value is, which stage or shard made it, and at which step. Every node computes the same bits for the same name, so a value can be taken from anyone who has it. A node asks for what it lacks, by name, of a node that holds it or will make it, which gives it once it has it; nothing is sent unasked.

## Code

The folders are the system's parts, in the order this page tells them: the small computer each node stands for (`device/`), what a node computes (`model/`), the rules that keep a request alive (`protocol/`), the two worlds they run in (`runtime/`, `simulator/`), and, in Python, the emulator that makes one host many small devices (`emulator/`), the runs, what they measure and what follows from them (`experiments/`); `tests/` has the checks of the whole system.

The C++ parts are layers, each with a single concern:

| part | what it does | what it does not know |
|---|---|---|
| `device/` | the small computer a node stands for: its spec, its clock, its one core | what runs on it |
| `model/` | computes the model on one node | anything about networks |
| `protocol/` | every rule of the distributed system | the model; it does no I/O and reads no clock |
| `runtime/` | runs the protocol and the model in real processes on a real network | |
| `simulator/` | runs a whole network in one process, with a simulated network and compute | |

How the model is cut across the nodes belongs to the parts that use it: a run's layout to the protocol (`protocol/layout.h`), what a node holds of the model to the model (`model/shard.h`), what a layout's layers cost a node to the model too (`model/costs/`), and a node's memory budget to the runtime (`runtime/node/budget.h`).

Each of the layers is a namespace of its own (`device`, `model`, `protocol`, `runtime`, `simulator`; not nested by subfolder): a header names what it uses of another with that namespace (`protocol::Datagram`), and a `.cpp` file may use the namespaces it includes (`using namespace protocol;`); programs and tests have none of their own, and `main()` is global. Includes are written from the repository's root (`"protocol/node.h"`); `tests/layers.py` checks that each layer includes only the layers under it. Each part's directory has a `CMakeLists.txt` listing its own sources and programs and what they use; the one at the root holds what they share and builds everything into `build/`. The unit tests are apart from the code, under `tests/`, in the source's tree: a file for each unit tested, under that unit's path (`tests/protocol/graph_test.cpp` tests `protocol/graph.h`), and `tests/layers.py` checks that no test is anywhere else ([tests/](#tests-the-whole-systems-checks)); `ctest` in `build/` runs the C++ tests and the simulator's scenarios.

### model/: the model on one node

A step goes through three layers, each a folder that uses only the ones before it: `model/` itself holds the model, `model/step/` a step's mathematics as graphs, and `model/run/` what runs a step. What a node holds of the model (`model/shard`) is among the model's own files, the device's time (`model/run/pad`) is charged in a step, and what a layout's layers cost (`model/costs/graph_sizes`, `model/costs/layer_costs`) is over the running of a step: they are in the model's library. `tests/layers.py` checks it, and the order of the files within each folder.

#### model/: the model

| file | what |
|---|---|
| `gguf_model` | reads the model's GGUF files and their metadata |
| `hparams` | the model's hyper-parameters as its GGUF gives them, checked against what the engine implements |
| `weights` | a node's weights: loaded, repacked, and cut to the node's ranges when layers are split |
| `tables` | the two tables read a few rows at a time, from the model's files (on a node without them, by one that has them) |
| `shard` | what a node holds of the model: its layers, its rows of the output head, its share of split layers (`ShardSpec`, `ModelShard`), worked out in one place |
| `model` | the weights a node holds (`Model`) |
| `kv_cache` | a request's KV cache on the node: its state of the node's layers, and its bytes as a snapshot or a checkpoint (`KvCache`) |

#### model/step/: a step's mathematics

| file | what |
|---|---|
| `stage_plan` | a stage's step cut into graphs at its all-reduces, in the order the step runs them (`StagePlan`) |
| `inputs` | what a step's graphs read that is made on the host: the positions, the cells attention reads and its mask, QSA's inputs, the table rows a step reads, this node's experts of the router's choice |
| `graph` | the model's operations, built on ggml (the same computation as llama.cpp) |
| `built.h` | one built graph with its inputs and outputs (`BuiltGraph`), and what builds it (`GraphBuilder`) |
| `subgraph` | the graph of each subgraph of a stage's plan: which operations, on which inputs, giving what |

#### model/run/: running a step

| file | what |
|---|---|
| `cpu_backend` | the CPU backend a step computes on, with a thread pool of its own made once and kept (`CpuBackend`), so that no graph makes and frees a pool |
| `host_costs` | the host's costs the device's time is charged by: a product's and every other op's, the plan's lines of them, and measuring them |
| `pad` | makes a fast host behave like a slower device, by charging each operation the device's time and sleeping until it is due (`CpuPad`) |
| `row_reader` | a step's table rows, read of the node's storage, or given with the step on a node without the tables, and the next step's read ahead (`RowReader`) |
| `graph_cache` | which graphs a `Runner` keeps for reuse between steps (`GraphCache`) |
| `runner` | runs one step (`Runner`): walks the stage's plan, builds each subgraph's graph or runs a kept one, and does the all-reduces between them; it keeps a step's host vectors and the buffers that carry values between subgraphs for the next step, so a step allocates little |

#### model/costs/: what a layout's layers cost a node

| file | what |
|---|---|
| `graph_sizes` | measures how much memory each graph takes, by building it without computing anything |
| `layer_costs` | how much memory a node of a given layout needs, item by item, and how to divide the layers among the stages |

### device/: the small computer a node stands for

| file | what |
|---|---|
| `clock.h` | the device's clock, made of the host's monotonic clock (dilated in a slowed run); a thread's CPU time and its instructions; sleeping |
| `spec.h` | the device a node stands for: its CPU, memory, cache and storage speeds, its core's network work (`DeviceSpec`, `StorageSpec`); the Duo 256M's, the simulation's and the tests' (`duo256m`) |
| `memory.h` | the device's memory as an op sees it: what its cache holds (`DeviceCache`), and an op as long as its compute or its cold bytes at the memory's bandwidth, whichever is the longer (`roofline`) |
| `core.h` | the device's one core: its protocol's and kernel's network work first, the compute when none runs (`CoreTimeline`; `SharedDevice` for the runtime's threads), which the runtime and the simulator share ([compute.md](compute.md#the-cores-network-work)) |

### protocol/: the distributed system's rules

[protocol.md](protocol.md) explains the rules.

The protocol has two parties, the nodes and a request's requester, which talk only by datagrams; a node holds the coordinator's role itself when it takes it over. `protocol/` is one folder, its files in layers, each including only those before it (`tests/layers.py` checks it). Their unit tests are under `tests/protocol/`, in one program, `protocol-tests`.

| file | what |
|---|---|
| `layout.h`, `layout.cpp` | a run's layout (`Layout`): shards, the nodes' homes, what each node stores and the nodes that store each shard, the stages that read tables and the nodes that hold them, the head's partners; what an endpoint's number stands for (a node or a requester) |
| `names.h` | a request's name (`RequestId`), its values' (`Name`), an attempt, the request, what every node is told of a lane (`Told`, joined, never overwritten), what a node tells of itself (`Self`) and of its work in a lane (`LaneRecord`); the nodes' order |
| `bytes.h` | an int32 in a value's bytes |
| `request_steps.h`, `request_steps.cpp` | how a request's tokens are cut into steps (`RequestSteps`) |
| `reduce.h` | an all-reduce's arithmetic, which the compute, the protocol and the simulator share: how partial sums make the sum, how the head's bests make the token, how a sum is cut into slices and put back together |
| `settings.h`, `settings.cpp` | the protocol's settings (`Settings`), and those derived from the network (`derive_times`) |
| `io.h` | what the protocol needs from outside: the network (`NodeNetwork`), the compute (`ComputeSide`), the storage (`NodeStorage`) |
| `datagram.h`, `datagram.cpp` | the one datagram (`Datagram`): its head (stamp, echo, what it is told, the record), a coordinator's wish and the nodes off their home, the names asked or a piece of a value; its encoding; a value cut into pieces |
| `evidence.h` | what a node has heard of the others (`Evidence`): fresh, absent, neither; whom to ask for a value (`whom_to_ask`) |
| `graph.h`, `graph.cpp` | a request's values as a graph, of the layout and the request's steps (`Graph`): who makes a value, who may hold it, what a step takes, what a node holds by its record |
| `rules.h`, `rules.cpp` | the spec's definitions over what a coordinator believes (`View`): a shard's progress, the lowest, a value lost, a shard stalled, the completed checkpoint raised, a new attempt's start |
| `memory.h`, `memory.cpp` | what a node holds of the protocol's at most, item by item, as a node's budget counts it |
| `requester.h`, `requester.cpp` | the requester (`Requester`): tells the coordinator, gives the request and its tokens, takes the tokens by name |
| `node.h`, `node.cpp`, `node_run.cpp`, `node_fetch.cpp`, `node_give.cpp`, `node_coordinator.cpp` | a node (`Node`): one loop that joins what it is told, takes what a node says of itself and the pieces it lacks, then does what it can now (`node.cpp`: the process); a request's run on it, its values, KV cache and steps (`node_run.cpp`); what it lacks and whom it asks (`node_fetch.cpp`); what others ask of it, and its outbox at its link up's pace (`node_give.cpp`); holding the coordinator's role, its polls, decisions and admissions (`node_coordinator.cpp`) |

### runtime/: the protocol in real processes

A run has two kinds of process: a device's, which runs its node (and the coordinator's role when the node takes it on), and a request's requester. `runtime/` itself holds what both need, the library `runtime`. `runtime/node/` is a device's own: the library `node`, which alone links the model, and the `compute-node` program. `runtime/requester/` is the `requester` program. The requester includes nothing of a node's (`tests/layers.py` checks it).

#### runtime/node/: a node

| file | what |
|---|---|
| `node.cpp` | the `compute-node` program: a device's protocol (`protocol::Node`), at its endpoint, on its core and its link up; it stops cleanly when asked, whatever it is doing |
| `compute` | the compute side: one thread per request, the all-reduces, saving and restoring KV caches |
| `allreduce_handoff.h` | a step's wait at an all-reduce, between its request's thread and the loop's: what it takes, what goes (`AllreduceHandoff`) |
| `shard` | loading the node's shard from its storage; the tables' rows it holds, read for others; its model reached only with the CPU held (`ShardSlot::with_cpu`) |
| `cpu_turns` | sharing the node's one CPU between steps (`CpuTurns`) |
| `disk_storage` | a node's storage: the shards it keeps, a shard's ranges read and written, the tables' rows read for others, and its checkpoints (`DiskStorage`) |
| `budget` | a node's memory, item by item (`Budget`); a node whose budget does not fit its device does not start |
| `mem.h` | memory allocator settings for a node with little memory |

A node's memory by its budget is `runtime/node/budget`, in the library `node`.

#### runtime/requester/: a request's requester

| file | what |
|---|---|
| `requester.cpp` | the `requester` program: one request's requester; it ends once it has every token |

#### runtime/: what every process needs

| file | what |
|---|---|
| `endpoint` | a device's network: a UDP socket for each endpoint the process hosts (a node's process: its node; a requester's: itself), each at the address the plan gives; what comes handed to its endpoint in the device's turns of its core, what the protocol's link up lets go sent as the core has sent it; a message to the device's other endpoint handed over in the process |
| `device` | a device on the host (`HostDevice`): what a process's endpoints share of the device it stands for, its one core as the loop uses it (its network work charged, the protocol's events each in its turn) and its storage's turns |
| `loop` | the single thread that runs the protocol and its network |
| `net` | sockets: UDP datagrams |
| `log` | the process's log, and the counters it reports |
| `process` | what a device's or a requester's process does at start and at exit |
| `run_plan` | the run plan that every process of a run reads (`RunPlan`), and where each endpoint is (`plan_address`) |

### simulator/: the protocol of a whole run in one process

The simulator runs every device of a network (its node) and every requester in one process, in virtual time, with a simulated network and a stand-in for the model. It runs the same protocol code as the real nodes. [simulation/](simulation/README.md) explains it.

The simulator is in layers, each a folder that uses only the ones before it: `simulator/cluster/` the cluster (the hosts, their storage and compute, the network, the faults given to a run), `simulator/oracle/` the oracle, which reads a cluster and never changes it, `simulator/` itself, which builds clusters, runs them and judges them, and `simulator/scenarios/` what it runs: the scenarios and random faults; `main.cpp`, the program, is on all of it. Its unit tests (the simulated network, the oracle's times) are under `tests/simulator/`, in one program, `simulator-tests`. `tests/layers.py` checks it, and the order of the files within each folder.

| `cluster/` | what |
|---|---|
| `event_queue.h` | virtual time: one ordered queue of small fixed-size events (`EventQueue`) |
| `rng.h` | random draws, all from the run's seed |
| `config.h` | a run's configuration: the network, the device, the made-up model (its test constants, or a model's profile), the bugs planted on purpose |
| `fake_model.h` | the stand-in model: a step's output is a hash of its inputs |
| `world.h`, `world.cpp` | what every part of a run reads: time, the layout, the link, the settings, the configuration, the references, the run's record, the model on the layout |
| `reference.h`, `reference.cpp` | a request computed in one place: its tokens and every shard's KV cache after each step |
| `network.h`, `network.cpp` | the simulated network: each device's link up and down, the wide-area network between them, datagrams packet by packet, and cuts |
| `machine.h`, `machine.cpp` | a node's machine, the device it is: its power, its process's lives, its one core and the protocol's events in their turns of it |
| `storage.h`, `storage.cpp` | a node's storage: its shards and checkpoints |
| `compute.h`, `compute.cpp` | a node's compute side, on the stand-in model |
| `simulated_cluster.h`, `simulated_cluster.cpp` | the simulated cluster: every device and requester on the network, the faults' operations, and what watches it |
| `faults.h`, `faults.cpp` | the faults given to a run, parsed and put on the queue |

| `oracle/` | what |
|---|---|
| `ground_truth.h`, `ground_truth.cpp` | what is true of a request in a cluster, and how far it can get with what there is |
| `oracle.h`, `oracle.cpp` | the oracle: as a run goes, each input, each recomputation, every second; and the checks at its end |

| file | what |
|---|---|
| `options.h`, `options.cpp` | `simulate`'s options |
| `report.h`, `report.cpp` | what a run found, and its counts and line of results |
| `run.h`, `run.cpp` | building a run, running it until it has settled, and judging it |
| `main.cpp` | the `simulate` program, on all of it |

| `scenarios/` | what |
|---|---|
| `suite.h`, `suite.cpp` | the hand-written scenarios, each with its expected outcome |
| `random.h`, `random.cpp` | runs with faults drawn at random from a seed |

### emulator/, experiments/: the Python

- `emulator/`: the emulator that makes the host behave like many small nodes ([emulator.md](emulator.md)); its programs in C (`launch.c`, `burn.c`, the probes its checks run), and `freq_lock.sh`, which locks the host's cores to one clock speed for timed runs ([emulator.md](emulator.md#cpu)).
- `experiments/`: running the system, comparing the model with llama.cpp, and the llama.cpp baseline ([experiments.md](experiments.md)); with two programs in C++: `model-check` (`model_check/`), which compares the model with llama.cpp layer by layer and token by token, and `dump-ref` (`dump_ref.cpp`), which saves llama.cpp's reference outputs; and the instruments `calibrate` (`run/calibrate.cpp`: the tables of the host's costs a device's time is charged by, made once for a run), `model-info` (`predict/model_info.cpp`: the model's tensors, a node's memory budget for any layout, and the model on a layout as the simulator takes it) and `pad-bench` (`bench/pad_bench.cpp`: one shard's steps at a device's speed, and where the time and memory go).

Their unit tests are under `tests/experiments/` and `tests/emulator/` (`test_*.py`; `uv run -m unittest discover -p 'test_*.py'` from the repository's root).

### tests/: the whole system's checks

The unit tests of every part, apart from the code they test, in the source's tree: a file for each unit tested, under that unit's path (`tests/protocol/rules_test.cpp` tests `protocol/rules.h`), whatever program it is built into. Four C++ programs on one frame, `tests/check.h`: a test registers itself (`TEST`) and runs in its file's order, the files in the program's link order (`tests/CMakeLists.txt`); `CHECK` counts a check and ends its test if it fails, `CHECK_THROWS` checks that an expression throws; `tests/main.cpp` runs every test and counts. The programs: `protocol-tests` (`tests/protocol/`), `model-tests` (`tests/model/`), `runtime-tests` (`tests/runtime/`, and the device's core, clock, memory and storage in `tests/device/`), `simulator-tests` (`tests/simulator/`); a program's `harness.h`, where it has one, holds the fixtures of several files' tests. The Python's are in `tests/experiments/` and `tests/emulator/`.

| file | what |
|---|---|
| `layers.py` | checks that no unit test is outside `tests/`, and that each layer of the C++ includes only the layers under it: the model and the protocol know nothing of each other; `device/` is under everything; within the device, the model, the protocol and the simulator, each file includes only those below it |
| `check.sh` | the whole check of a change: build, tests, the simulator's standard outputs, the mutants, `layers.py`, lint, and optionally the model and five local runs |
| `mutations/` | the code broken on purpose, as patches, to check that the checks catch it: coordinators that take a shard for stalled as soon as one node of it cannot progress (the simulator's oracle must report a recomputation that is not the first since the last fault), every all-reduce's sum one unit in the last place off (a local run must fail). `check.sh` builds a copy of the source with each; the code itself has no switch for them |
| `sim_outputs.sh` | produces the simulator's 14 standard outputs. A change that keeps the protocol's behaviour must leave them byte for byte the same |
| `scale_dynamic.py` | runs the target layout at 321, 961 and 1601 nodes, three quarters of them killed, and checks that what one event costs a device's core does not grow with the nodes and stays under a tenth of a poll period (what `scale_bounds.py` checks in the code, run) |
