# The system

This system runs one large language model, Qwen4-35B-A3B (35 billion parameters, 20 GiB quantized), on many small computers at once, using only their CPUs. Each computer is a **node**, and none of them matters on its own: any node can crash, pause, come back, or lose its network, and the model keeps answering. Every token it produces is exactly the same, bit for bit, as the token one big machine would produce.

This page gives the big picture and a map of the code. Two pages go deeper:

- [compute.md](compute.md): how the nodes divide the model's computation between them.
- [protocol.md](protocol.md): how the nodes and coordinators keep going when nodes fail.
- [models.md](models.md): the models every predicted number comes from, each with its formula and where it was checked.

## Roles

### Stages and shards

The model is cut two ways.

- **By depth, into stages.** The model's layers are divided into G consecutive groups called **stages**. Stage 0 holds the first layers, and the last stage holds the final ones.
- **By width, into shards.** Within a stage, every layer is split P ways. Each part is a **shard**, so shard (g, k) holds part k of every layer in stage g. The number k is the shard's **rank** in its stage.

A run therefore has S = G × P shards, numbered q = g × P + k. The layout of the wide-area network is 20 × 16, 320 shards ([compute.md](compute.md#the-budgets-of-four-layouts)); on a rack's network it was 14 × 16, 224 shards. With P = 1 nothing is split, and the stages simply form a pipeline.

Besides its layers, every shard holds a range of the rows of the **output head**, the final layer that turns the model's last hidden state into a score for each word of the vocabulary.

### Nodes

A node works on one shard, or on none while its device holds a request's coordinator.

- **Home shard.** At the start, node n works on shard n mod S, its home shard. It only moves to another shard when a coordinator assigns it there.
- **Replication.** Several nodes can work on the same shard, as many as the replication factor, and all of them compute every step. None of them leads. If one fails, the others carry on.
- **Storage.** Each node has storage that survives the process. It holds a few shards (the home shard and the c − 1 after it: [The network](protocol.md#the-network)), plus **checkpoints**: saved copies of requests' KV caches. A node loads a shard from its storage; one its storage does not hold, it first pulls into its storage of the nodes that store it, several at once.
- **Tables.** Two large tables (the token embeddings and the PLE layer's n-gram table) are read only a few rows at a time. They are kept by the nodes of the stage that reads them. A node of that stage without its own copy has each step's rows of one that has, before the step begins.

### Coordinators and requesters

Each request has a **coordinator**. The coordinator:

1. takes the generated tokens as they come, and hands them on to the request's requester;
2. regularly polls each shard's representative for its **record**, which says what the node is doing and what it holds (a shard in doubt, every node of it); its polls carry the tokens, and each representative passes them on to its shard's other nodes;
3. makes the protocol's two decisions. If no node is working on some shard, the coordinator **assigns** one. If no node of some shard can progress, the coordinator has the request **recomputed**.

The coordinator is a role, not a computer of its own. One node's device holds it beside its node, which leaves its shard for it. If that device fails, the next node in the request's order of succession takes the role over ([protocol.md](protocol.md#the-coordinators-role)): every node has what a coordinator needs to begin, the request and its tokens. A run of S shards therefore needs at least S + 1 nodes.

Each request also has a **requester**, outside the nodes: it sends the request to every node and takes the tokens. It decides nothing.

### A token's way

Each step takes some tokens: a chunk of the prompt, or the one token generated just before.

1. Stage 0's nodes take the step's tokens.
2. Within a stage, each node computes its part of each layer. Because a layer is split across the P shards, the parts must be combined. This is an **all-reduce**: every shard sends its **partial sum**, and every node adds the P partial sums in the same order, by rank. Every node of the stage then holds exactly the same hidden state, bit for bit. A layer needs two all-reduces, after the mixer and after the experts; the PLE layer, which mixes in the n-gram table, one more where its products are split, and a layer four more where its hyper-connection mixes are: each is split only where the reads it saves take longer than the all-reduces it adds, on the network of the spec the mixes not ([compute.md](compute.md#when-a-weight-is-worth-splitting)). With P = 1 there are none.
3. The stage hands its hidden state to every node of the next stage.
4. After the last stage, the output head picks the next token. The last stage sends the head's input to every shard. Every shard scores the words in its slice of the head and reports its best word to a partner on the last stage. One more all-reduce, among the last stage's shards, picks the best word of all. That word is the step's token: the coordinator takes it and hands it on to the requester, and stage 0 takes it for the next step.

### Values by name

Everything nodes send each other is a **value with a name**. The name says what the value is, which stage or shard made it, and at which step. Every node computes the same bits for the same name, so a value can be taken from anyone who has it. Normally one node of a shard pushes what it computed to the nodes that need it. A node that is missing a value pulls it by name from anyone who holds it.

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

Each of the layers is a namespace of its own (`device`, `model`, `protocol`, `runtime`, `simulator`; not nested by subfolder): a header names what it uses of another with that namespace (`protocol::Msg`), and a `.cpp` file may use the namespaces it includes (`using namespace protocol;`); programs and tests have none of their own, and `main()` is global. Includes are written from the repository's root (`"protocol/node/node.h"`); `tests/layers.py` checks that each layer includes only the layers under it, and that a header field whose meaning depends on the kind of message is read only through `protocol/msg.h`. Each part's directory has a `CMakeLists.txt` listing its own sources and programs and what they use; the one at the root holds what they share and builds everything into `build/`. The unit tests are apart from the code, under `tests/`, in the source's tree: a file for each unit tested, under that unit's path (`tests/protocol/node/delivery/pulling_test.cpp` tests `protocol/node/delivery/pulling.h`), and `tests/layers.py` checks that no test is anywhere else ([tests/](#tests-the-whole-systems-checks)); `ctest` in `build/` runs the C++ tests and the simulator's scenarios.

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

The protocol has three actors, the nodes, a request's coordinator and its requester, which talk only by messages. `protocol/node/` is a node, `protocol/coordinator/` the coordinator, `protocol/requester/` the requester, and `protocol/` itself holds what they share: a run's settings, the messages on the wire, who holds a request's coordinator, and the tokens collected. None of the actors includes another's files, and the shared ones include none of theirs. `protocol/device/` is a device's protocol whole (`Device`: its link up, the coordinators it holds beside its node, its node): it is on `protocol/node/` and `protocol/coordinator/`, and a node asks the coordinators only through `CoordinatorRoleHost` (`protocol/io.h`). `tests/layers.py` checks all of it. A run's layout, which all of them read, is `protocol/layout.h`. Their unit tests are under `tests/protocol/`, in one program, `protocol-tests`.

#### protocol/node/: a node

A node is its things, the spec's transitions of a request, the rules that get values and KV caches there, and a loop ([protocol.md](protocol.md#the-code-layer-by-layer)), in layers by the model's concepts, a folder each, from the lowest: `base/` (the node's clock, and its log, counts and trace of transitions), `membership/` (the evidence: the directory, whom it heard, the others' records of a request, its coordinators), `assignment/` (the shard the node serves, its loading, whether it may leave), `values/` (a value's life: the values held, what a request waits for, what the nodes asked answered, a lost value), `kv_cache/` (the KV cache's state, where a request's comes from, the checkpoints the storage holds), `step/` (the step being computed), `request/` (a request on the node, `NodeRequest`: its core, which only the spec's transitions write, and its evidence; the transitions, each a function named as the spec's action, in three classes by what they deal with, the request's life (`RequestActions`), computing a step (`Computing`) and the KV cache chain (`KvCacheChain`); and the coordinator's role this node takes over), `delivery/` (delivery: the transport, pulling and serving pulls, what came straight from the others, a KV cache given within a shard, a value's messages, the records exchanged, `RequestDelivery`, which holds the request with what delivery keeps of it, and `Pushes`, pushing as the core sees it), `pushing/` (pushing, an optimization over the core: it implements `Pushes`, and the core includes nothing of it); the loop is at the root. Each layer includes only those below it, and the files of a folder are in a line too (`tests/layers.py`). A thing's state is private: only its own methods change it, and a request's core only its transitions (the three classes are `NodeRequest`'s friends). A rule of delivery is bound to one request at a time: it reads the request and writes only its own parts of `RequestDelivery`, and sends. The loop takes the events: each is a transition, the reactions that follow it, then the scheduling, which asks its policies by name (`Policies`, at the root: whether to ask for a KV cache, to look for a lost value, to take a coordinator over; whether there is room for a prompt, a step ahead, an early partial sum, a copy). Here from the top, a folder at a time, each folder's files from the highest.

| file | what |
|---|---|
| `node_checks.h`, `node_checks.cpp` | the node's invariants (`NodeChecks`), checked after every event by the simulation and the tests; what a stall report says of a request (`describe_wait`) |
| `node.h`, `node.cpp` | the node, the loop (`Node`): the events in, the tick, each event's transition, the reactions that follow it, and the scheduling with its policies. Its other files go by the kind of event: `node_records.cpp` (records, assignments, loading, the coordinator's role), `node_values.cpp` (a value that came, the values kept), `node_compute.cpp` (computing a step), `node_kv_cache.cpp` (the KV cache chain: KV caches and checkpoints) |
| `policies.h`, `policies.cpp` | the node's policies, the choices the model leaves open, asked by the scheduling alone (`Policies`): when (catching up, looking for a lost value, taking a coordinator over, taking a checkpoint) and how much (requests in their prompt at once, the steps in flight, early partial sums, a checkpoint copy's room) |
| `pushing/pushing.h`, `pushing/pushing.cpp` | sending what the node made to those who will need it, interleaved; to whom it pushes late, for a while, the nodes and coordinators its pushes do not reach (`LateReceivers`); pushing's conclusions for the core (`Pushing`, which implements `Pushes`) |
| `pushing/pushing_nodes.h`, `pushing/pushing_nodes.cpp` | the tensor-parallel groups and hot standbys, and who pushes what a shard makes to whom by them, where a value goes, whether a node is catching up, by the layout and the evidence (`TensorParallelGroups`, `route`, `catching_up`) |
| `delivery/record_exchange.h`, `delivery/record_exchange.cpp` | the records exchanged between nodes: this node's record told (to its neighbours, in answer to a poll, to an assignment it refuses), the directory's anti-entropy, the records a node that became ready is told, a record learned into the directory (`RecordExchange`) |
| `delivery/pulling.h`, `delivery/pulling.cpp` | asking for the values a request waits for, in the one order, of its locations, first or everyone; the request itself, which every node needs (`Pulling`) |
| `delivery/pull_timing.h`, `delivery/pull_timing.cpp` | when a value waited for is pulled, by the evidence of where it is: made, missing, still coming (`PullTiming`) |
| `delivery/bulk_pulling.h`, `delivery/bulk_pulling.cpp` | pulling in bulk at the node's pace: a checkpoint's or a KV cache's pieces a window at a time, whom a checkpoint is asked of, a KV cache asked of the nodes of the shard (`BulkPulling`); the pace of all it pulls in bulk (`BulkPacing`) |
| `delivery/shard_pulling.h`, `delivery/shard_pulling.cpp` | a shard it is to load pulled into its storage, in ranges, of several holders at once (`ShardPulling`) |
| `delivery/table_rows.h`, `delivery/table_rows.cpp` | a step's rows of the tables, on a node without them, asked of one that has them; and those read for others (`TableRowsPulling`, `TableRowsGiving`) |
| `delivery/checkpoint_copies.h`, `delivery/checkpoint_copies.cpp` | sending a checkpoint's copies to this node's share of the storage locations off its shard (`CheckpointCopies`) |
| `delivery/pull_serving.h`, `delivery/pull_serving.cpp` | answering a pull (a value; a checkpoint or a shard's range the storage holds, given once read: `BulkGiving`), keeping a promise to say when a value is made, and giving a KV cache (`PullServing`) |
| `delivery/own_record.h`, `delivery/own_record.cpp` | the node's own record, from where it is and each request, and whom it is told to (`OwnRecord`) |
| `delivery/pushes.h` | pushing as the core sees it (`Pushes`), in its conclusions: what should have come unasked and is missed, the parity that makes it up still to come, whose link up is busy with it, whether the sum whole comes in place of the partial sums; the evidence that a push misses a node |
| `delivery/value_msgs.h`, `delivery/value_msgs.cpp` | the message a value goes in from this node, pushed or given, and where this node's sending of it went (`value_msg`, `token_msg`, `sent_to`, `in_flight`) |
| `delivery/request_delivery.h`, `delivery/request_delivery.cpp` | a request on a node with what delivery keeps of it (`RequestDelivery`), its parts each a class of its own: the nodes promised each of its values (`Promises`); where each value went from this node, of the copy kept (`Sent`, `ValueDestinations`); whom the pulling asked and how they answered, how far the asking went (`AskedPeers`); what came straight from the others, how far each has made and this stage's all-reduces told (`PeerArrivals`); a KV cache given from one node of a shard to another, both sides, and when each node asked this one for one (`KvCacheTransfer`); its checkpoints' copies to the storage locations off its shard, which goes now, to which still, those in flight (`CheckpointReplication`); whether a node that took a KV cache is still catching up, and whether its record has said it caught up (`CatchingUp`) |
| `delivery/receiving.h`, `delivery/receiving.cpp` | what of a request's values is coming in pieces, the pull of each one's pieces node by node (`PiecePull`), the node asked for each, when each last came (`Receiving`) |
| `delivery/transport.h`, `delivery/transport.cpp` | delivery: one message, a value in pieces, through a third node, at the pace of the node's link (`Transport`) |
| `request/coordinator_role.h`, `request/coordinator_role.cpp` | the request's coordinator's role as this node takes it over and holds it: whether it can (TakeOver's guard), what its coordinator starts from, whether it steps down (`CoordinatorRole`) |
| `request/computing.h`, `request/computing.cpp` | computing a request's steps (`Computing`): what it waits for (`wanted`), whether it takes a value that came, a step begun, its all-reduces gathered and summed, and the transitions MakePart, MakeSum and Finish |
| `request/kv_cache_chain.h`, `request/kv_cache_chain.cpp` | the KV cache chain (`KvCacheChain`): where a request's KV cache comes from, the checkpoints kept, a snapshot taken, and the transitions TakeStart, CatchUp and Save |
| `request/actions.h`, `request/actions.cpp` | the spec's transitions of a request's life (`RequestActions`): learned, its prompt pulled, a value or token taken, Follow, a lost value declared, its KV cache lost, given back, its values dropped, its end |
| `request/locations.h`, `request/locations.cpp` | where a request's values can be, first or everyone who can have one (`locations`), and the first value it waits for that is lost, by the answers (`lost_value`): DeclareLost's guard |
| `request/node_request.h` | a request on a node (`NodeRequest`): its core (the attempt, its prompt's steps, values, KV cache, what it waits for, the step being computed), which only the transitions write, and its evidence (`RequestEvidence`); the definitions read of it whole (`works_from`, `can_progress_from`, `node_can_progress`, `checkpoint_retention`) |
| `step/head.h` | on a stage before the last, the head's rows it computes for the last stage (`HeadRows`), and its partial sums of the head the stage's partner asked for before they were made, whose inputs it waits for (`HeadDemands`) |
| `step/step_computation.h`, `step/step_computation.cpp` | the step being computed and its all-reduces (`StepComputation`, `AllreducePlan`) |
| `kv_cache/kv_cache_source.h`, `kv_cache/kv_cache_source.cpp` | where a request's own KV cache comes from when the node has none (`KvCacheSource`) |
| `kv_cache/kv_cache_state.h` | the shard's KV cache on the compute side, whether it is catching up, the snapshot being taken, and which step's checkpoint the snapshot being taken is for (which steps get one: `Policies::checkpoint_due`) (`KvCacheState`) |
| `kv_cache/stored_checkpoints.h`, `kv_cache/stored_checkpoints.cpp` | the checkpoints the node's storage holds, and those being read (`StoredCheckpoints`) |
| `values/lost.h`, `values/lost.cpp` | a lost value: a value nobody has and nobody will make again in the attempt, by the answers (`lost`, `checkpoint_lost`) |
| `values/value_wait.h`, `values/value_wait.cpp` | what a request waits for and since when, and whether a value it waits for is lost (`ValueWait`) |
| `values/value_answers.h` | what the nodes asked about the values a request waits for answered in this wait (`ValueAnswers`, `MissingValue`) |
| `values/value_store.h`, `values/value_store.cpp` | a request's values, from a value's coming or making here to its going (`ValueStore`): its values (`Value`, each a copy of its own) and tokens, and what is counted of them |
| `assignment/stored_shards.h`, `assignment/stored_shards.cpp` | the shards its storage holds, the ranges of the one it pulls written, the ranges read for others (`StoredShards`) |
| `assignment/assignment.h`, `assignment/assignment.cpp` | where the node is: its shard (none while its device holds a coordinator) and the shard whose weights it has, an assignment's checks, loading, whether it can be spared for a coordinator's role (`Assignment`) |
| `membership/request_coordinators.h` | a request's coordinators as a node knows them (`RequestCoordinators`): when one was last heard of, the age the node's messages pass on, the request's expiry, the coordinators heard here; the node's place in the order of succession, and whether the request is at its start |
| `membership/peer_records.h`, `membership/peer_records.cpp` | the others' records of a request, the last stage's step, and the lowest progress (`PeerRecords`) |
| `membership/node_context.h` | the node's facts as a request's things and the rules read them (`NodeContext`, made by `Assignment`): its number, shard and whether it is ready, the layout and settings, the clock, the directory and contacts, and the one order |
| `membership/contacts.h`, `membership/contacts.cpp` | when each node and coordinator was heard from, and sent to, and through whom (`Contacts`) |
| `membership/directory.h`, `membership/directory.cpp` | the other nodes' records it has, and the exchange that keeps directories alike (`Directory`) |
| `base/node_log.h` | the node's log and counts (`NodeLog`, `NodeCounts`), and its transitions' lines of the trace (`trace.h`) |
| `base/node_clock.h` | now, and the earliest time something is due (`NodeClock`) |

#### protocol/coordinator/: a request's coordinator

| file | what |
|---|---|
| `coordinator.h`, `coordinator.cpp` | a request's coordinator, the core (`Coordinator`): the events, polling (each poll with the node's place and the tokens it lacks), the two decisions, handing the tokens on to the requester, sending |
| `decisions.h`, `decisions.cpp` | what a period's view tells of the request (`greatest_attempt`, `last_stage_progress`, `lowest_progress`), and the two decisions: each period's summary of the shards from its view, on which Recompute decides (`ShardSummary`), and the assignments sent (`Assignments`) |
| `coordinator_checks.h`, `coordinator_checks.cpp` | the coordinator's invariants (`CoordinatorChecks`), checked after every event by the simulation beside the nodes'; the coordinator knows nothing of them |
| `node_view.h`, `node_view.cpp` | what the coordinator has of the nodes (`NodeView`) and a period's view of them (`View`), when it polls each node and the locations its polls tell (`PollSchedule`) |

#### protocol/requester/: a request's requester

| file | what |
|---|---|
| `requester.h`, `requester.cpp` | the requester (`Requester`): sends the request to every node, takes the tokens, pulls those it lacks by name |

#### protocol/device/: a device's protocol, and the coordinators it holds

| file | what |
|---|---|
| `device.h` | the protocol of one device (`Device`): its link up, the coordinators it holds, its node, each made with the others it calls, in that order; the runtime and the simulation each make one for a device and give it its events ([embedding.md](embedding.md): how another system would) |
| `coordinator_roles.h`, `coordinator_roles.cpp` | the coordinators a device holds beside its node (`CoordinatorRoles`): made when the node takes a role over, given the messages to the coordinator endpoint by request, ended when done or when the node steps down |

#### protocol/: what the actors share

| file | what |
|---|---|
| `layout.h`, `layout.cpp` | a run's layout (`Layout`): shards, nodes, and what each node stores; what an endpoint's number stands for (a node, a device's coordinator endpoint, or a requester) |
| `settings.h`, `settings.cpp` | the protocol's settings (`Settings`) |
| `link.h`, `link.cpp` | a device's network link as the protocol reckons it: its link up, the one queue everything the device sends waits in and leaves from a segment at a time (`Uplink`), and the link down's windows (`Downlink`); the room its sockets keep (`datagram_room`) |
| `msg.h`, `msg.cpp` | the messages and the values' names; one type for each kind of message, whose fields, and those of what it carries, are listed once, in the order they go (`wire` in `msg.cpp`): one list writes, reads and checks it, and gives the least bytes each thing takes; its encode and decode alone read and write the header fields it gives a meaning (`tests/layers.py` checks that nothing else in the protocol, the runtime or the simulator does) and pack its data; a list that grows with the network in as many messages as it takes, each one datagram (`record_msgs`, `pull_msgs`) |
| `wire.h` | the wire format: a message is a 64-byte header and its data, shared by the runtime and the simulator |
| `pieces.h`, `pieces.cpp` | cutting a value into pieces (`Link::piece_max`: its parity, a piece and two bytes more, is a message too; made, or described for sending from the value's bytes: `PieceRun`) and putting it back together (one buffer the pieces are copied into as they come: `IncomingValue`) |
| `relay.h`, `relay.cpp` | asking through a third node when two nodes cannot reach each other, and how an answer goes back (`answer_route`), a node's and a coordinator's alike |
| `order.h` | the one order in which a node picks whom to ask for something (`ask_order`) |
| `value_roles.h`, `value_roles.cpp` | a request's values as a graph, from a value's name and the layout (`ValueRoles`): who makes each value and what shows it made, who takes it and whom it is pulled from, the forms it is waited for in and the sum that stands for it, whether it is of a stage's step or of the KV cache, and who pushes it to whom; the variants that make a step faster (all-reduces in slices, the head's through a partner) are known here only |
| `request_steps.h`, `request_steps.cpp` | how a request's tokens are cut into steps, and what a node knows of them (`RequestShape`) |
| `reduce.h` | an all-reduce's arithmetic, which the compute, the protocol and the simulator share: how partial sums make the sum, how the head's bests make the token, how a sum is cut into slices and put back together |
| `completed_checkpoint.h` | the checkpoints a recomputation may start from (`CheckpointRetention`: the completed checkpoint and after it, and the attempt's start), a node's and the coordinator's alike |
| `collected_tokens.h`, `collected_tokens.cpp` | the tokens collected, by number, and when each came (`CollectedTokens`), the coordinator's and the requester's |
| `succession.h`, `succession.cpp` | who holds a request's coordinator: the order of succession, a node's place, the poll round |
| `leave_guard.h`, `leave_guard.cpp` | Assign's guard, one rule for the coordinator that assigns and for a node that would take a coordinator's role over: who stays on a shard when another node of it would leave (`LeaveGuard`), by how far the nodes' KV caches are (`farther`) |
| `io.h` | what the protocol needs from outside: the network (`NodeNetwork`), the compute (`ComputeSide`), the storage (`NodeStorage`), the device that holds coordinators (`CoordinatorRoleHost`) |
| `trace.h`, `trace.cpp` | a line of the trace for each transition of a node's or a coordinator's state, named by the specification's action, and a value's name in it; written only when the driver traces (`NodeNetwork::tracing`) |

### runtime/: the protocol in real processes

A run has two kinds of process: a device's, which runs its node and the coordinators the device holds, and a request's requester. `runtime/` itself holds what both need, the library `runtime`. `runtime/node/` is a device's own: the library `node`, which alone links the model, and the `compute-node` program. `runtime/requester/` is the `requester` program. The requester includes nothing of a node's (`tests/layers.py` checks it).

#### runtime/node/: a node

| file | what |
|---|---|
| `node.cpp` | the `compute-node` program: a device's protocol (`protocol::Device`: its node and the coordinators it holds), at two endpoints that share its core and its link up; it stops cleanly when asked, whatever it is doing |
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
| `endpoint` | a device's network: a UDP socket for each endpoint the process hosts (a node's process: its node and its coordinator endpoint; a requester's: itself), each at the address the plan gives; what comes handed to its endpoint in the device's turns of its core, what the protocol's link up lets go sent as the core has sent it; a message to the device's other endpoint handed over in the process |
| `device` | a device on the host (`HostDevice`): what a process's endpoints share of the device it stands for, its one core as the loop uses it (its network work charged, the protocol's events each in its turn) and its storage's turns |
| `loop` | the single thread that runs the protocol and its network |
| `net` | sockets: UDP datagrams |
| `log` | the process's log, and the counters it reports |
| `process` | what a device's or a requester's process does at start and at exit |
| `run_plan` | the run plan that every process of a run reads (`RunPlan`), and where each endpoint is (`plan_address`) |

### simulator/: the protocol of a whole run in one process

The simulator runs every device of a network (its node and the coordinators it holds) and every requester in one process, in virtual time, with a simulated network and a stand-in for the model. It runs the same protocol code as the real nodes. [simulation/](simulation/README.md) explains it.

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
| `ground_truth.h`, `ground_truth.cpp` | the oracle's ground truth of a cluster: who holds a KV cache that can progress, the fixed point, the oracle's times |
| `oracle.h`, `oracle.cpp` | the oracle as a run goes: each recomputation, each assignment, every second |
| `invariants.cpp` | the checks at the end of a run |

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

The unit tests of every part, apart from the code they test, in the source's tree: a file for each unit tested, under that unit's path (`tests/protocol/node/request/kv_cache_chain_test.cpp` tests `protocol/node/request/kv_cache_chain.h`), whatever program it is built into. Four C++ programs on one frame, `tests/check.h`: a test registers itself (`TEST`) and runs in its file's order, the files in the program's link order (`tests/CMakeLists.txt`); `CHECK` counts a check and ends its test if it fails, `CHECK_THROWS` checks that an expression throws; `tests/main.cpp` runs every test and counts. Each program's `harness.h` holds the fixtures of several files' tests: `protocol-tests` (`tests/protocol/`), `model-tests` (`tests/model/`), `runtime-tests` (`tests/runtime/`, and the device's core, clock, memory and storage in `tests/device/`), `simulator-tests` (`tests/simulator/`). The Python's are in `tests/experiments/` and `tests/emulator/`.

| file | what |
|---|---|
| `layers.py` | checks that no unit test is outside `tests/`, and that each layer of the C++ includes only the layers under it: the model and the protocol know nothing of each other, nor a node's protocol, a coordinator's and a requester's; `device/` is under everything; within the device, the model, the simulator, a node's protocol and a coordinator's, each file includes only those below it |
| `check.sh` | the whole check of a change: build, tests, the simulator's standard outputs, the mutants, `layers.py`, lint, and optionally the model and five local runs |
| `mutations/` | the code broken on purpose, as patches, to check that the checks catch it: coordinators that recompute too soon (the simulator's oracle must report it), every all-reduce's sum one unit in the last place off (a local run must fail). `check.sh` builds a copy of the source with each; the code itself has no switch for them |
| `sim_outputs.sh` | produces the simulator's 14 standard outputs. A change that keeps the protocol's behaviour must leave them byte for byte the same |
| `scale_dynamic.py` | runs the target layout at 321, 961 and 1601 nodes, three quarters of them killed, and checks that what one event costs a device's core does not grow with the nodes and stays under a tenth of a poll period (what `scale_bounds.py` checks in the code, run) |
