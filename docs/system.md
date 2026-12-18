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

`base/` and each of the four layers is a namespace of its own (`base`, `model`, `protocol`, `runtime`, `simulator`; not nested by subfolder): a header names what it uses of another with that namespace (`protocol::Msg`), and a `.cpp` file may use the namespaces it includes (`using namespace protocol;`); programs and tests have none of their own, and `main()` is global. Includes are written from the repository's root (`"protocol/node/node.h"`); `tests/layers.py` checks that each layer includes only the layers under it, and that a header field whose meaning depends on the kind of message is read only through `protocol/msg.h`. Each part's directory has a `CMakeLists.txt` listing its own sources and programs and what they use; the one at the root holds what they share and builds everything into `build/`. The unit tests are apart from the code, under `tests/`, in the source's tree: a file for each unit tested, under that unit's path (`tests/protocol/node/delivery/pulling_test.cpp` tests `protocol/node/delivery/pulling.h`), and `tests/layers.py` checks that no test is anywhere else ([tests/](#tests-the-whole-systems-checks)); `ctest` in `build/` runs the C++ tests and the simulator's scenarios.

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

### device/: the small computer a node stands for

| file | what |
|---|---|
| `device.h` | the device a node stands for: its CPU, memory, cache and storage speeds, its core's network work (`Device`, `StorageSpec`) |
| `core.h` | the device's one core: its protocol's and kernel's network work first, the compute when none runs (`CoreTimeline`; `SharedCore` for the runtime's threads), which the runtime and the simulator share ([compute.md](compute.md#the-cores-network-work)) |
| `pad` | makes a fast host behave like a slower device, by charging each operation the device's time and sleeping until it is due |
| `pad_bench.cpp` | `pad-bench`: runs one shard's steps at a device's speed and reports where the time and memory go |

### protocol/: the distributed system's rules

[protocol.md](protocol.md) explains the rules.

The protocol has three actors, the nodes, a request's client and its requester, which talk only by messages. `protocol/node/` is a node, `protocol/coordinator/` the client, `protocol/requester/` the requester, and `protocol/` itself holds what they share: a run's settings, the messages on the wire, who holds a request's client, and the tokens collected. None of the actors includes another's files, and the shared ones include none of theirs. `protocol/device/` is what a device holds beside its node, the clients: it is on `protocol/coordinator/`, and a node asks it only through `ClientRoleHost` (`protocol/io.h`). `tests/layers.py` checks all of it. A run's layout, which all of them read, is `layout/layout.h`. Their unit tests are under `tests/protocol/`, in one program, `protocol-tests`.

#### protocol/node/: a node

A node is its units, its rules and a loop ([protocol.md](protocol.md#the-code-layer-by-layer)), in layers by the model's concepts, a folder each, from the lowest: `base/` (the node's clock, and its log, counts and trace of transitions), `membership/` (the evidence: the directory, whom it heard, the others' records of a request), `assignment/` (the shard the node serves, its loading, whether it may leave), `values/` (a value's life), `kv_cache/` (the state chain), `step/` (computing a step), `request/` (the request's client's role this node takes over), `delivery/` (getting there: the transport, pushing, pulling and serving pulls, the records exchanged, and `NodeRequest`, which holds a request's things of every layer); the loop is at the root. Each layer includes only those below it, and the files of a folder are in a line too (`tests/layers.py`). A thing's state is private: only its own methods change it. A request's things read only what they are given and send nothing; a request is in slices by layer (what the state chain's rules see of it, what computing's see, and the whole); the rules, one or more to a layer, hold no state, read and write the things, and call the compute side or send; the loop takes the events and calls them in order. Here from the top.

| file | what |
|---|---|
| `node_checks.h`, `node_checks.cpp` | the node's invariants (`NodeChecks`), checked after every event by the simulation and the tests; what a stall report says of a request (`describe_wait`) |
| `node.h`, `node.cpp` | the node, the loop (`Node`): the events in, the tick, a request's life, each event's calls to the rules in order. Its other files go by the kind of event: `node_records.cpp` (records, assignments, loading, the client's role), `node_values.cpp` (a value that came, the values kept), `node_compute.cpp` (computing a step), `node_states.cpp` (the state chain: whole states and checkpoints) |
| `delivery/record_exchange.h`, `delivery/record_exchange.cpp` | the records exchanged between nodes: this node's record told, the directory's anti-entropy, the records a node that became ready is told, a record learned into the directory (`RecordExchange`) |
| `delivery/pulling.h`, `delivery/pulling.cpp` | asking for the values a request waits for, in the one order; a dead end by the answers (`Pulling`) |
| `delivery/pull_timing.h`, `delivery/pull_timing.cpp` | when a value waited for is pulled, by the evidence of where it is: made, lost, still coming (`PullTiming`) |
| `delivery/bulk_pulling.h`, `delivery/bulk_pulling.cpp` | pulling in bulk at the node's pace: a checkpoint's or a whole state's pieces a window at a time, whom a checkpoint is asked of, a whole state asked of the nodes of the shard (`BulkPulling`) |
| `delivery/pull_serving.h`, `delivery/pull_serving.cpp` | answering a pull (a value, a checkpoint the storage holds), and giving a whole state (`PullServing`) |
| `delivery/pushing.h`, `delivery/pushing.cpp` | sending what the node made to those who will need it, and a checkpoint's copies to its storers (`Pushing`) |
| `prompt_admission.h`, `prompt_admission.cpp` | how many requests stage 0 lets into their prompt at once (`PromptAdmission`) |
| `delivery/own_record.h`, `delivery/own_record.cpp` | the node's own record, from where it is and each request, and whom it is told to (`OwnRecord`) |
| `delivery/pushers.h`, `delivery/pushers.cpp` | who pushes what a shard makes to whom, and whether a node is catching up, by the records (`pushes_by_record` and the rest) |
| `delivery/node_request.h` | a request on a node (`NodeRequest`): its computing's slice and how it is delivered |
| `delivery/checkpoint_replication.h`, `delivery/checkpoint_replication.cpp` | a checkpoint's copies to the storers off its shard (`CheckpointReplication`) |
| `kv_cache/state_transfer.h`, `kv_cache/state_transfer.cpp` | a whole state given from one node of a shard to another, both sides (`StateTransfer`) |
| `delivery/asked_peers.h`, `delivery/asked_peers.cpp` | how the pulling of what a request waits for goes: whom it asked and how they answered, how far the asking went (`AskedPeers`) |
| `delivery/late_receivers.h`, `delivery/late_receivers.cpp` | the nodes and clients a request's pushes do not reach, pushed to as well for a while (`LateReceivers`) |
| `request/client_role.h`, `request/client_role.cpp` | the request's client's role as this node takes it over and holds it: when, what its client starts from, whether it yields (`ClientRole`) |
| `step/computing.h`, `step/computing.cpp` | computing a request's steps: what computing's rules see of a request (`StepRequest`), what it waits for (`wanted`), and its rules (`Computing`): the request taken, a step begun, its all-reduces gathered and summed, a step done |
| `step/step_computation.h`, `step/step_computation.cpp` | the step being computed and its all-reduces (`StepComputation`, `AllreducePlan`), the head's rows (`HeadRows`) |
| `kv_cache/state_chain.h`, `kv_cache/state_chain.cpp` | the state chain: what its rules see of a request (`KvCacheRequest`), where the state comes from (`works_from`, `start_source`), and its rules (`StateChain`): the start taken, a checkpoint restored and saved, the common checkpoint heard, checkpoints dropped |
| `kv_cache/state_recovery.h`, `kv_cache/state_recovery.cpp` | where a request's own state comes from when the node has none (`StateRecovery`) |
| `kv_cache/shard_state.h`, `kv_cache/shard_state.cpp` | the shard's state on the compute side, whether it is catching up, the snapshot being taken, and which checkpoint it saves (`ShardState`) |
| `kv_cache/value_wait.h`, `kv_cache/value_wait.cpp` | what a request waits for and since when, and whether it is stuck (`ValueWait`) |
| `values/dead_end.h`, `values/dead_end.cpp` | a dead end: a value nobody has and nobody will make again in the attempt, by the answers (`dead_end`, `checkpoint_dead_end`) |
| `values/value_store.h`, `values/value_store.cpp` | a request's values, each from the first that is known of it to its going (`ValueStore`): what is here whole, its values and tokens and where each value went (`Value`, `ValueDestinations`), and what is exchanged of each with the others (`ValueExchange`): what came of it in pieces, the answers to this node's pulls of it (`MissingValue`), its pieces pulled node by node (`PiecePull`), the node asked for it, the nodes promised it |
| `membership/request_clients.h` | a request's clients as a node knows them (`RequestClients`): when one was last heard of, the age the node's messages pass on, the request's expiry, the clients heard here; the node's place in the order of succession, and when it takes the role over |
| `membership/peer_arrivals.h`, `membership/peer_arrivals.cpp` | what came straight from the others in a request: how far each has made, this stage's all-reduces told, who asked for a state (`PeerArrivals`) |
| `membership/peer_records.h`, `membership/peer_records.cpp` | the others' records of a request, the last stage's step, and the least of the shards' fronts (`PeerRecords`) |
| `assignment/membership.h`, `assignment/membership.cpp` | where the node is: its shard (none while its device holds a client) and the shard whose weights it has, an assignment's checks, loading, whether it can be spared for a client's role (`Membership`) |
| `membership/node_facts.h` | the node's facts as a request's things and the rules read them (`NodeFacts`, made by `Membership`): its number, shard and whether it is ready, the layout and settings, the clock, the directory and contacts, and the one order |
| `kv_cache/stored_checkpoints.h`, `kv_cache/stored_checkpoints.cpp` | the checkpoints the node's storage holds, and those being read (`StoredCheckpoints`) |
| `delivery/transport.h`, `delivery/transport.cpp` | getting there: one message, a value in pieces, through a third node, at the pace of the node's link (`Transport`) |
| `membership/contacts.h`, `membership/contacts.cpp` | when each node and client was heard from, and sent to, and through whom (`Contacts`) |
| `membership/directory.h`, `membership/directory.cpp` | the other nodes' records it has, and the exchange that keeps directories alike (`Directory`) |
| `base/node_log.h`, `base/node_log.cpp` | the node's log and counts (`NodeLog`, `NodeCounts`), and its transitions' lines of the trace (`trace.h`) |
| `base/node_clock.h` | now, and the earliest time something is due (`NodeClock`) |

#### protocol/coordinator/: a request's client

| file | what |
|---|---|
| `client.h`, `client.cpp` | a request's client, the core (`Client`): the events, polling (each poll with the node's place and the tokens it lacks), the two decisions, handing the tokens on to the requester, sending |
| `decisions.h`, `decisions.cpp` | what a period's view tells of the request (`greatest_attempt`, `last_step`, `least_front`), and the two decisions: each period's summary of the shards from its view, on which Recompute decides (`ShardSummary`), and the assignments sent (`Assignments`) |
| `node_view.h`, `node_view.cpp` | what the client has of the nodes (`NodeView`) and a period's view of them (`View`), when it polls each node and the holders its polls tell (`PollSchedule`) |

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
| `trace.h`, `trace.cpp` | a line of the trace for each transition of a node's or a client's state, named by the specification's action, and a value's name in it; written only when the driver traces (`NodeNetwork::tracing`) |
| `pieces.h`, `pieces.cpp` | cutting a value into datagram-sized pieces (made, or described for sending from the value's bytes: `PieceRun`) and putting it back together (one buffer the pieces are copied into as they come: `IncomingValue`) |
| `relay.h`, `relay.cpp` | asking through a third node when two nodes cannot reach each other, and how an answer goes back (`answer_way`), a node's and a client's alike |
| `link.h`, `link.cpp` | a node's network link and how full it is in each direction |
| `settings.h`, `settings.cpp` | the protocol's settings (`Settings`) |
| `request_steps.h`, `request_steps.cpp` | how a request's tokens are cut into steps, and what a node knows of them (`RequestShape`) |
| `msg.h`, `msg.cpp` | the messages and the values' names; one type for each kind of message, whose encode and decode alone read and write the header fields it gives a meaning (`tests/layers.py` checks that nothing else in the protocol, the runtime or the simulator does) and pack its data |
| `value_roles.h`, `value_roles.cpp` | a request's values as a graph, from a value's name and the layout (`ValueRoles`): who makes each value and what shows it made, who takes it and whom it is pulled from, the forms it is waited for in and the sum that stands for it, whether it is of a stage's step or of the state, and who pushes it to whom; the variants that make a step faster (all-reduces in slices, the head's through a partner, a pusher in each domain) are known here only |
| `wire.h` | the wire format and the TCP connection's behaviour, shared by the runtime and the simulator |
| `reduce.h` | an all-reduce's arithmetic, which the compute, the protocol and the simulator share: how partial sums make the sum, how the head's bests make the token, how a sum is cut into slices and put back together |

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

Their unit tests are under `tests/experiments/` and `tests/emulator/` (`test_*.py`; `uv run -m unittest discover -p 'test_*.py'` from the repository's root).

### tests/: the whole system's checks

The unit tests of every part, apart from the code they test, in the source's tree: a file for each unit tested, under that unit's path (`tests/protocol/node/kv_cache/state_chain_test.cpp` tests `protocol/node/kv_cache/state_chain.h`), whatever program it is built into. Three C++ programs, each with its table, `main.cpp`, which runs the tests in order, and its `harness.h`, its `CHECK` and the fixtures of several files' tests (`tests/CMakeLists.txt`): `protocol-tests` (`tests/protocol/`, and the layout's, `tests/layout/layout_test.cpp`), `model-tests` (`tests/model/`, the device's time charged in `tests/device/`, what a layout's layers cost in `tests/layout/`), `runtime-tests` (`tests/runtime/`, the device's core and the run's clock in `tests/device/` and `tests/base/`). The Python's are in `tests/experiments/` and `tests/emulator/`.

| file | what |
|---|---|
| `layers.py` | checks that no unit test is outside `tests/`, and that each layer of the C++ includes only the layers under it: the model and the protocol know nothing of each other, nor a node's protocol, a client's and a requester's; each file of `layout/` and `device/` is at its own level; within the model, the simulator, a node's protocol and a client's, each file includes only those below it |
| `check.sh` | the whole check of a change: build, tests, the simulator's standard outputs, `layers.py`, lint, and optionally the model and four local runs |
| `sim_outputs.sh` | produces the simulator's 13 standard outputs. A change that keeps the protocol's behaviour must leave them byte for byte the same |
