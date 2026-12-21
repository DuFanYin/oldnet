# Using the protocol in another system

The protocol (`protocol/`, [protocol.md](protocol.md)) holds no thread, no socket, no file and no clock of its own. A system that uses it gives each node a network, a compute side and a storage through three interfaces, and gives it events with the time. This repository does so twice: the runtime, on processes and UDP sockets (`runtime/`), and the simulator, on simulated time (`simulator/`). Another system does what they do.

## A node and a requester

`protocol::Node` (`protocol/node.h`) is one device's protocol: its node, which holds the coordinator's role itself when it takes it over. It is made of the layout, the settings (with those of the network derived: `derive_times`, `protocol/settings.h`), the node's number, its network, its compute side and its storage. It is then started (`Node::start`) with its life (`Life`: the incarnation its storage gives, one more than the one before, and a draw no other process has; the runtime draws it from the system's entropy), the shards its storage holds and the checkpoints it kept.

Each call into it is an event, given the time it happens (the device's clock in nanoseconds, never going back while the process lives; it may begin anywhere when the process starts again); the system makes them one at a time, on one thread for the node:

| event | when |
|---|---|
| `Node::message(t, from, bytes)` | a datagram came from endpoint `from` |
| `Node::tick(t)` | at least every `Node::tick_ns()` |
| `Node::loaded`, `partial_out`, `sum_out`, `hidden_out`, `done`, `head_made`, `snapshot_ready`, `kv_cache_lost` | the compute side answers (below) |
| `Node::checkpoint_written`, `checkpoint_read_done`, `shard_read_done`, `shard_written`, `rows_read_done` | the storage answers (below) |

`protocol::Requester` (`protocol/requester.h`) is a request's requester, made of the layout, the settings, its endpoint's number, a number of its own for the request (one it has not used before), its prompt and the tokens it asks for; it takes `start`, `message` and `tick` alike, and needs only a network.

## What the system gives it

The three interfaces are in `protocol/io.h`; each call's contract is said where it is declared.

**`NodeNetwork`**: `send(to, bytes)` sends one datagram to endpoint `to` (a node, `0 .. N − 1`, or a requester), at most the least MTU's less the IP and UDP headers, 1232 bytes (`protocol/datagram.h`), as UDP does: it may be lost, doubled or late, and nothing is answered. `log` takes the protocol's lines. The protocol paces what it sends itself, at its link up's rate ([protocol.md](protocol.md#asking-for-what-it-lacks)): the network sends what it is given, as given.

**`ComputeSide`**: the model. `load(shard, epoch)` loads a shard's weights, answered by `Node::loaded`. `compute(job)` computes a step: it answers its partial sums as made (`Node::partial_out`), takes their sums back (`allreduce_in`) and answers what it adds (`sum_out`), what the stage hands on (`hidden_out`) and the step's end (`done`). `head` computes this node's rows of the output head (`head_made`); `snapshot` and `restore` copy a KV cache out and in (`snapshot_ready`; a restore leaves a step under way); `forget` drops one. A request is computed as a **run** (`RunId`): each call names it, each answer carries its number, and a run over is never named again; at most `requests_at_once` runs are under way. `shard_bytes`, `rows_history`, `allreduce_bytes` and `handoff_bytes` say what a layout's shards are made of, which the protocol plans by.

**`NodeStorage`**: the device's storage. Checkpoints, each named by its lane, admission, shard and step (`CheckpointId`), are put (`checkpoint_put`, answered by `Node::checkpoint_written`), read (`checkpoint_read`, `checkpoint_read_done`) and dropped; a shard's ranges are read and written (`shard_read`, `shard_write`, `shard_read_done`, `shard_written`) and the shard said stored (`shard_stored`); a step's rows of the tables are read (`rows_read`, `rows_read_done`); an incarnation the node learnt of the others' echoes, its storage having been wiped, is kept for its next start (`incarnation_put`). What is written outlives the process: a node that restarts is started with what its storage holds.

## The two implementations here

| interface | the runtime | the simulator |
|---|---|---|
| the events | `runtime/node/node.cpp` (one event loop a process: `runtime/loop.h`) | `simulator/cluster/machine.cpp` (an event queue: `simulator/cluster/world.h`) |
| `NodeNetwork` | `runtime/endpoint.cpp` (UDP) | `simulator/cluster/simulated_cluster.h` (`NodeIo`, the simulated network) |
| `ComputeSide` | `runtime/node/compute.cpp` (`RealCompute`, the model on llama.cpp's ggml) | `simulator/cluster/compute.cpp` (`FakeCompute`, a stand-in of the model's timing and bytes) |
| `NodeStorage` | `runtime/node/disk_storage.cpp` (`DiskStorage`, files) | `simulator/cluster/storage.cpp` (`FakeStorage`) |

Both charge a device's time the same way, by the facts in `device/` (its core, its memory, its storage, its link): [compute.md](compute.md) says how.

## Compatibility

The interfaces change as the protocol does, and say nothing of versions. The wire does: a datagram of another version (its first byte: `protocol/datagram.cpp`) is dropped, so nodes of different builds never take each other's datagrams.
