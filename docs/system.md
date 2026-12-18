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

Besides its layers, every shard holds a range of the rows of the **output head**, the final layer that turns the model's last hidden state into a score for each word of the vocabulary.

### Nodes

A node works on one shard, or on none while its device holds a request's client.

- **Home shard.** At the start, node n works on shard n mod S, its home shard. It only moves to another shard when a client assigns it there.
- **Replicas.** Several nodes can work on the same shard. These are the shard's replicas, and all of them compute every step. None of them leads. If one fails, the others carry on.
- **Storage.** Each node has storage that survives the process. It holds a few shards (the home shard and c − 1 others, spread over different parts of the network: [domains](protocol.md#domains)), plus **checkpoints**: saved copies of requests' states. A node loads a shard from its storage, or fetches it over the network from a node that stores it.
- **Tables.** Two large tables (the token embeddings and the PLE layer's n-gram table) are read only a few rows at a time. They are kept by the nodes of the stage that reads them. A node of that stage without its own copy asks another node for the rows each step needs.

### Clients and requesters

Each request has a **client**. The client:

1. takes the generated tokens as they come, and hands them on to the request's requester;
2. regularly polls every node for its **record**, which says what the node is doing and what it holds; its polls carry the tokens to every node;
3. makes the protocol's two decisions. If no node is working on some shard, the client **assigns** one. If no node of some shard can go on, the client has the request **recomputed**.

The client is a role, not a computer of its own. One node's device holds it beside its node, which leaves its shard for it. If that device fails, the next node in the request's order of succession takes the role over ([protocol.md](protocol.md#the-clients-role)): every node has what a client needs to begin, the request and its tokens. A run of S shards therefore needs at least S + 1 nodes.

Each request also has a **requester**, outside the nodes: it sends the request to every node and takes the tokens. It decides nothing.

### A token's way

Each step takes some tokens: a chunk of the prompt, or the one token generated just before.

1. Stage 0's nodes take the step's tokens.
2. Within a stage, each node computes its part of each layer. Because a layer is split across the P shards, the parts must be combined. This is an **all-reduce**: every shard sends its **partial sum**, and every node adds the P partial sums in the same order, by rank. Every node of the stage then holds exactly the same hidden state, bit for bit. A layer needs six all-reduces. The PLE layer, which mixes in the n-gram table, needs one more. With P = 1 there are none.
3. The stage hands its hidden state to every node of the next stage.
4. After the last stage, the output head picks the next token. The last stage sends the head's input to every shard. Every shard scores the words in its slice of the head and reports its best word to a partner on the last stage. One more all-reduce, among the last stage's shards, picks the best word of all. That word is the step's token: the client takes it and hands it on to the requester, and stage 0 takes it for the next step.

### Values by name

Everything nodes send each other is a **value with a name**. The name says what the value is, which stage or shard made it, and at which step. Every node computes the same bits for the same name, so a value can be taken from anyone who has it. Normally one node of a shard pushes what it computed to the nodes that need it. A node that is missing a value pulls it by name from anyone who holds it.

## Code

The folders are the system's parts, in the order this page tells them: what a node computes (`model/`), how the model is cut across the nodes (`layout/`), the small computer each node stands for (`device/`), the rules that keep a request alive (`protocol/`), the two worlds they run in (`runtime/`, `simulator/`), and, in Python, the emulator that makes one host many small devices (`emulator/`), the runs and what they measure (`experiments/`) and what follows from them (`analysis/`). Under them, `base/` has a few helpers every part uses; `tests/` has the checks of the whole system.

Four of the C++ parts are layers, each with a single concern:

| part | what it does | what it does not know |
|---|---|---|
| `model/` | computes the model on one node | anything about networks |
| `protocol/` | every rule of the distributed system | the model; it does no I/O and reads no clock |
| `runtime/` | runs the protocol and the model in real processes on a real network | |
| `simulator/` | runs a whole network in one process, with a simulated network and compute | |

`layout/` and `device/` are parts of the system but not layers: each of their files is at the level of the part it serves. The layout's geometry is under the protocol; what a node holds of the model is among the model's own files; what a layout's layers cost is over the running of a step, and a node's budget over the runtime's root; the device's spec and its core are under the model, the runtime and the simulator, and the device's time is charged within a step. So neither has a library or a namespace of its own: each file joins the library of its level, and is in the namespace of the code it serves (`protocol::Layout`, `model::ModelShard`, `model::CpuPad`, `base::Device`, `runtime::Budget`).

`base/` and each of the four layers is a namespace of its own (`base`, `model`, `protocol`, `runtime`, `simulator`; not nested by subfolder): a header names what it uses of another with that namespace (`protocol::Msg`), and a `.cpp` file may use the namespaces it includes (`using namespace protocol;`); programs and tests have none of their own, and `main()` is global. Includes are written from the repository's root (`"protocol/node/node.h"`); `tests/layers.py` checks that each layer includes only the layers under it, and that a header field whose meaning depends on the kind of message is read only through `protocol/msg.h`. Each part's directory has a `CMakeLists.txt` listing its own sources, programs and unit tests and what they use; the one at the root holds what they share and builds everything into `build/`. Each unit test is beside the code it tests (`*_test.cpp`, `*_tests.cpp`, `test_*.py`); `ctest` in `build/` runs the C++ tests and the simulator's scenarios.

### base/: helpers for every part (headers only)

| file | what |
|---|---|
| `util.h` | fatal errors (`die`) and formatted strings (`strf`) |
| `clock.h` | the monotonic clock, a thread's CPU time and its instructions, sleeping |

### model/: the model on one node

A step goes through three layers, each a folder that uses only the ones before it: `model/` itself holds the model, `model/step/` a step's mathematics as graphs, and `model/run/` what runs a step. What a node holds of the model (`layout/model_shard`) is among the model's own files, the device's time (`device/pad`) is charged in a step, and what a layout's layers cost (`layout/graph_sizes`, `layout/layer_costs`) is over the running of a step: they are in the model's library. `tests/layers.py` checks it, and the order of the files within each folder.

#### model/: the model

| file | what |
|---|---|
| `gguf_model` | reads the model's GGUF files and their metadata |
| `hparams` | the model's hyper-parameters as its GGUF gives them, checked against what the engine implements |
| `weights` | a node's weights: loaded, repacked, and cut to the node's ranges when layers are split |
| `tables` | the two tables read a few rows at a time, from the model's files or from another node |
| `model` | the weights a node holds, and a request's state on the node (`SequenceState`) |
| `model_tests.cpp` | `model-tests`: the model's parts that need no model file, and the device's time and the division of the layers on made-up numbers |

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
| `row_reader` | a step's table rows, read where they are, and the next step's read ahead (`RowReader`) |
| `graph_cache` | which graphs a `Runner` keeps for reuse between steps (`GraphCache`) |
| `runner` | runs one step (`Runner`): walks the stage's plan, builds each subgraph's graph or runs a kept one, and does the all-reduces between them; it keeps a step's host vectors and the buffers that carry values between subgraphs for the next step, so a step allocates little |

### layout/: how the model is cut across the nodes

A run's layout, what each node holds of the model, and what that costs a node. Each file is at the level of the part it serves (above).

| file | what |
|---|---|
| `layout.h`, `layout.cpp` | a run's layout (`Layout`): shards, nodes, and what each node stores; what an endpoint's number stands for (a node, a device's client endpoint, or a requester). It includes nothing, and is all of `layout/` that the protocol, the runtime's root and the simulator include |
| `model_shard` | what a node holds of the model: its layers, its rows of the output head, its share of split layers (`ShardSpec`, `ModelShard`), worked out in one place |
| `graph_sizes` | measures how much memory each graph takes, by building it without computing anything |
| `layer_costs` | how much memory a node of a given layout needs, item by item, and how to divide the layers among the stages |
| `node_budget` | a node's memory, item by item (`Budget`); a node whose budget does not fit its device does not start |
| `model_info.cpp` | `model-info`: the model's tensors, and a node's memory budget for any layout |
| `layout_test.cpp` | the layout's tests, in `protocol-tests` |

### device/: the small computer a node stands for

| file | what |
|---|---|
| `device.h` | the device a node stands for: its CPU, memory, cache and storage speeds, its core's network work (`Device`, `StorageSpec`) |
| `core.h` | the device's one core: its protocol's and kernel's network work first, the compute when none runs (`CoreTimeline`; `SharedCore` for the runtime's threads), which the runtime and the simulator share ([compute.md](compute.md#the-cores-network-work)) |
| `pad` | makes a fast host behave like a slower device, by charging each operation the device's time and sleeping until it is due |
| `pad_bench.cpp` | `pad-bench`: runs one shard's steps at a device's speed and reports where the time and memory go |

### protocol/: the distributed system's rules

[protocol.md](protocol.md) explains the rules.

The protocol has three actors, the nodes, a request's client and its requester, which talk only by messages. `protocol/node/` is a node, `protocol/client/` the client, `protocol/requester/` the requester, and `protocol/` itself holds what they share: a run's settings, the messages on the wire, who holds a request's client, and the tokens collected. None of the actors includes another's files, and the shared ones include none of theirs. `protocol/device/` is what a device holds beside its node, the clients: it is on `protocol/client/`, and a node asks it only through `ClientRoleHost` (`protocol/io.h`). `tests/layers.py` checks all of it. A run's layout, which all of them read, is `layout/layout.h`. Each folder's unit tests are beside its files, in one program, `protocol-tests`.

#### protocol/node/: a node

A node is its things, four rules and a core ([protocol.md](protocol.md#what-is-on-a-node-and-on-a-client)). A thing's state is private: only its own methods change it. A request's things read only what they are given and send nothing; the rules read and write them and send; the core takes the events and calls them in order, and alone calls the compute side. The files are in one line, each including only those below it (`tests/layers.py`, which groups them by what of the protocol each is); here from the top.

| file | what |
|---|---|
| `node_checks.h`, `node_checks.cpp` | the node's invariants (`NodeChecks`), checked after every event by the simulation and the tests |
| `node.h`, `node.cpp` | the node, the core (`Node`): the events in, the tick, a request's life. Its other files go by the kind of event: `node_records.cpp` (records, assignments, loading, the client's role), `node_values.cpp` (a value that came, the values kept), `node_compute.cpp` (computing a step), `node_states.cpp` (whole states and checkpoints) |
| `pulling.h`, `pulling.cpp` | asking for the values a request waits for, in the one order (`Pulling`) |
| `bulk_pulling.h`, `bulk_pulling.cpp` | pulling in bulk at the node's pace: a checkpoint's or a whole state's pieces a window at a time, whom a checkpoint is asked of, a whole state asked of the nodes of the shard (`BulkPulling`) |
| `pull_serving.h`, `pull_serving.cpp` | answering a pull, and giving a whole state (`PullServing`) |
| `pushing.h`, `pushing.cpp` | sending what the node made to those who will need it, and a checkpoint's copies to its storers (`Pushing`) |
| `prompt_admission.h`, `prompt_admission.cpp` | how many requests stage 0 lets into their prompt at once (`PromptAdmission`) |
| `own_record.h`, `own_record.cpp` | the node's own record, from where it is and each request, and telling it (`OwnRecord`) |
| `pushers.h`, `pushers.cpp` | who pushes what a shard makes to whom, and whether a node is catching up, by the records (`pushes_by_record` and the rest) |
| `node_request.h`, `node_request.cpp` | a request on a node (`NodeRequest`): its things, its attempt, its clients, and the conclusions that read several of its things: where its state comes from, what it waits for |
| `request_clients.h` | a request's clients as a node knows them (`RequestClients`): when one was last heard of, the age the node's messages pass on, the request's expiry, the clients heard here; the node's place in the order of succession, and when it takes the role over |
| `state_recovery.h`, `state_recovery.cpp` | a request's state across faults: the checkpoint taken and its copies (`Checkpointing`), a whole state given and asked for, both sides (`StateTransfer`), where its own state comes from (`StateRecovery`) |
| `step_computation.h`, `step_computation.cpp` | a request's steps: its shape (`RequestShape`), the shard's state and the snapshot being taken of it (`ShardState`), the step being computed and its all-reduces (`StepComputation`, `AllreducePlan`), the head's rows (`HeadRows`) |
| `kept_values.h`, `kept_values.cpp` | what it keeps of a request: its values and tokens (`KeptValues`) and where each value went (`ValueDestinations`), promises (`Promises`), receivers shown late (`LateReceivers`) |
| `peer_records.h`, `peer_records.cpp` | the others' records of a request, the last stage's step, and the least of the shards' fronts (`PeerRecords`) |
| `peer_arrivals.h`, `peer_arrivals.cpp` | what came straight from the others in a request: how far each has made, this stage's all-reduces told, who asked for a state (`PeerArrivals`) |
| `value_wait.h`, `value_wait.cpp` | what a request waits for: values coming in pieces (`IncomingValues`), the nodes asked (`AskedPeers`), the wait and its missing values (`ValueWait`, `MissingValue`) |
| `membership.h`, `membership.cpp` | where the node is: its shard (none while its device holds a client) and the shard whose weights it has, an assignment's checks, loading, whether it can be spared for a client's role (`Membership`) |
| `node_facts.h` | the node's facts as a request's things and the rules read them (`NodeFacts`, made by `Membership`): its number, shard and whether it is ready, the layout and settings, the clock, the directory and contacts, and the one order |
| `stored_checkpoints.h`, `stored_checkpoints.cpp` | the checkpoints the node's storage holds, and those being read (`StoredCheckpoints`) |
| `transport.h`, `transport.cpp` | getting there: one message, a value in pieces, through a third node, at the pace of the node's link (`Transport`) |
| `contacts.h`, `contacts.cpp` | when each node and client was heard from, and sent to, and through whom (`Contacts`) |
| `directory.h`, `directory.cpp` | the other nodes' records it has, and the exchange that keeps directories alike (`Directory`) |
| `node_log.h`, `node_log.cpp` | the node's log and counts (`NodeLog`, `NodeCounts`), and the trace of its transitions when its driver asks for one |
| `node_clock.h` | now, and the earliest time something is due (`NodeClock`) |
| `value_roles.h`, `value_roles.cpp` | who makes each value, who pushes it to whom, and what each shard takes, from the value's name and the layout (`ValueRoles`) |

Its tests: a node on given messages (`node_test.cpp`), its directory (`directory_test.cpp`), values in pieces, pushed and pulled (`pieces_test.cpp`), and its invariants (`node_checks_test.cpp`).

#### protocol/client/: a request's client

| file | what |
|---|---|
| `client.h`, `client.cpp` | a request's client, the core (`Client`): the events, polling (each poll with the node's place and the tokens it lacks), the two decisions, handing the tokens on to the requester, sending |
| `decisions.h`, `decisions.cpp` | the two decisions: each period's summary of the shards from its view, on which Recompute decides (`ShardSummary`), and the assignments sent (`Assignments`) |
| `node_view.h`, `node_view.cpp` | what the client has of the nodes (`NodeView`) and a period's view of them (`View`), when it polls each node and the holders its polls tell (`PollSchedule`) |
| `client_test.cpp` | its tests: a client on given records |

#### protocol/requester/: a request's requester

| file | what |
|---|---|
| `requester.h`, `requester.cpp` | the requester (`Requester`): sends the request to every node, takes the tokens, pulls those it lacks by name |

#### protocol/device/: the clients a device holds

| file | what |
|---|---|
| `client_roles.h`, `client_roles.cpp` | the clients a device holds beside its node (`ClientRoles`): made when the node takes a role over, given the messages to the client endpoint by request, ended when done or when the node yields |

#### protocol/: what the actors share

| file | what |
|---|---|
| `common_checkpoint.h` | the checkpoints a recomputation may start from (`CheckpointsKept`: the common checkpoint and after it, and the attempt's start), a node's and the client's alike |
| `succession.h`, `succession.cpp` | who holds a request's client: the order of succession, a node's place, the poll round |
| `collected_tokens.h`, `collected_tokens.cpp` | the tokens collected, by number, and when each came (`CollectedTokens`), the client's and the requester's |
| `io.h` | what the protocol needs from outside: the network (`NodeNetwork`), the compute (`ComputeSide`), the storage (`NodeStorage`), the device that holds clients (`ClientRoleHost`) |
| `order.h` | the one order in which a node picks whom to ask for something (`ask_order`) |
| `pieces.h`, `pieces.cpp` | cutting a value into datagram-sized pieces (made, or described for sending from the value's bytes: `PieceRun`) and putting it back together (one buffer the pieces are copied into as they come: `IncomingValue`) |
| `relay.h`, `relay.cpp` | asking through a third node when two nodes cannot reach each other, and how an answer goes back (`answer_way`), a node's and a client's alike |
| `link.h`, `link.cpp` | a node's network link and how full it is in each direction |
| `settings.h`, `settings.cpp` | the protocol's settings (`Settings`) |
| `request_steps.h`, `request_steps.cpp` | how a request's tokens are cut into steps |
| `msg.h`, `msg.cpp` | the messages and the values' names; what each kind of message means by a header field, read and written only through the views here (`tests/layers.py` checks that nothing else in the protocol, the runtime or the simulator does), and the packing of each kind's data |
| `wire.h` | the wire format and the TCP connection's behaviour, shared by the runtime and the simulator |
| `reduce.h` | an all-reduce's arithmetic, which the compute, the protocol and the simulator share: how partial sums make the sum, how the head's bests make the token, how a sum is cut into slices and put back together |
| `test_main.cpp`, `test_harness.h` | `protocol-tests`: the table of the protocol's tests, run in order, and what they share |
| `msg_test.cpp`, `checkpoints_test.cpp`, `relay_test.cpp`, `client_role_test.cpp` | the tests of what the actors share: the messages, a value's roles, a request's steps and the settings; checkpoints, the client's side and the node's; the relay; the client's role and a device's clients |

### runtime/: the protocol in real processes

A run has two kinds of process: a device's, which runs its node and the clients the device holds, and a request's requester. `runtime/` itself holds what both need, the library `runtime`. `runtime/node/` is a device's own: the library `node`, which alone links the model, and the `compute-node` program. `runtime/requester/` is the `requester` program. The requester includes nothing of a node's (`tests/layers.py` checks it).

#### runtime/node/: a node

| file | what |
|---|---|
| `node.cpp` | the `compute-node` program: a device's node and the clients it holds (`ClientRoles`), at two endpoints that share its core and its link; it stops cleanly when asked, whatever it is doing |
| `compute` | the compute side: one thread per request, the all-reduces, saving and restoring states |
| `shard` | loading the node's shard, from its storage or over the network |
| `cpu_turns` | sharing the node's one CPU between steps (`CpuTurns`) |
| `disk_storage` | a node's storage: the shards it keeps and its checkpoints (`DiskStorage`) |
| `fetch` | fetching a shard's weights from another node |
| `rows` | asking another node for table rows, and answering such requests |
| `mem.h` | memory allocator settings for a node with little memory |

A node's memory by its budget is `layout/node_budget`, in the library `node`.

#### runtime/requester/: a request's requester

| file | what |
|---|---|
| `requester.cpp` | the `requester` program: one request's requester; it ends once it has every token |

#### runtime/: what every process needs

| file | what |
|---|---|
| `endpoint` | the process's network connections, each kept within a memory budget; a device's two endpoints hand their messages to each other within the process |
| `node_core` | a node's one core as its loop uses it: its network work charged, the protocol's events each in its turn (`NodeCore`) |
| `loop` | the single thread that runs the protocol and its network |
| `net` | sockets: TCP, UDP, multicast |
| `log` | the process's log, and the counters it reports |
| `process` | what a device's or a requester's process does at start and at exit |
| `run_plan` | the run plan that every process of a run reads (`RunPlan`), and where each endpoint is (`plan_address`) |
| `runtime_tests.cpp` | `runtime-tests`: the runtime's parts that need no model |

### simulator/: the protocol of a whole run in one process

The simulator runs every device of a network (its node and the clients it holds) and every requester in one process, in virtual time, with a simulated network and a stand-in for the model. It runs the same protocol code as the real nodes. [simulation.md](simulation.md) explains it.

The simulator is in four layers, each a folder that uses only the ones before it: `simulator/world/` the world (the hosts, their storage and compute, the network), `simulator/judge/` the judge, which reads a world and never changes it, `simulator/` itself the program, which builds worlds, runs them and judges them, and `simulator/scenarios/` what it runs: the scenarios, random faults, the odds and its self-checks. `tests/layers.py` checks it, and the order of the files within each folder.

| `world/` | what |
|---|---|
| `scheduler.h` | virtual time: one ordered queue of events |
| `rng.h` | random draws, all from the run's seed |
| `fake_model.h` | the stand-in model: a step's output is a hash of its inputs |
| `fake_network.h`, `fake_network.cpp` | the simulated network: links, switches, connections, and faults on them |
| `world_environment.h`, `world_environment.cpp` | what the world's parts stand on: the run's time, record, configuration and reference requests, and a node's machine (its power, its process's lives, its one core and the protocol's events in their turns of it) |
| `fake_storage.h`, `fake_storage.cpp` | a node's storage: its shards and checkpoints |
| `fake_compute.h`, `fake_compute.cpp` | a node's compute side, on the stand-in model |
| `world.h`, `world.cpp` | the world: every device and requester on the network, the faults' operations, and what watches it |

| `judge/` | what |
|---|---|
| `facts.h`, `facts.cpp` | the judge's facts of a world: who holds a usable state, the fixed point, the judge's times |
| `judge.h`, `judge.cpp` | the judge as a run goes: each recomputation, each assignment, every second |
| `invariants.cpp` | the checks at the end of a run |

| file | what |
|---|---|
| `main.cpp`, `options.cpp`, `simulate.h` | the `simulate` program, its options, and what its parts share |
| `run.cpp` | building a run, running it to the end, and judging it |

| `scenarios/` | what |
|---|---|
| `faults.cpp` | the faults given to a run |
| `suite.cpp` | the hand-written scenarios, each with its expected outcome |
| `random.cpp` | runs with faults drawn at random from a seed |
| `net_check.cpp`, `judge_check.cpp` | self-checks of the simulated network and of the judge |
| `odds.cpp` | the odds that a layout's storage still holds every shard after some of its domains are lost at once |

### emulator/, experiments/, analysis/: the Python

- `emulator/`: the emulator that makes the host behave like many small nodes ([emulator.md](emulator.md)); its programs in C (`launch.c`, `burn.c`, the probes its checks run), and `freq_lock.sh`, which locks the host's cores to one clock speed for timed runs ([emulator.md](emulator.md#cpu)).
- `experiments/`: running the system, comparing the model with llama.cpp, and the llama.cpp baseline ([experiments.md](experiments.md)); with two programs in C++: `model-check` (`model_check/`), which compares the model with llama.cpp layer by layer and token by token, and `dump-ref` (`dump_ref.cpp`), which saves llama.cpp's reference outputs.
- `analysis/`: layouts, the performance model, the odds of surviving, and the figures.

Their unit tests are beside them (`test_*.py`; `uv run -m unittest discover -p 'test_*.py'` from the repository's root).

### tests/: the whole system's checks

| file | what |
|---|---|
| `layers.py` | checks that each layer of the C++ includes only the layers under it: the model and the protocol know nothing of each other, nor a node's protocol, a client's and a requester's; each file of `layout/` and `device/` is at its own level; within the model, the simulator, a node's protocol and a client's, each file includes only those below it |
| `check.sh` | the whole check of a change: build, tests, the simulator's standard outputs, `layers.py`, lint, and optionally the model and four local runs |
| `sim_outputs.sh` | produces the simulator's 13 standard outputs. A change that keeps the protocol's behaviour must leave them byte for byte the same |
