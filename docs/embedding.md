# Using the protocol in another system

The protocol (`protocol/`, [protocol.md](protocol.md)) holds no thread, no socket, no file and no clock of its own. A system that uses it gives each device's protocol a network, a compute side and a storage through three interfaces, and gives it events with the time. This repository does so twice: the runtime, on processes and UDP sockets (`runtime/`), and the simulator, on simulated time (`simulator/`). Another system does what they do.

## A device's protocol

`protocol::Device` (`protocol/device/device.h`) is one device's protocol: its node, the request coordinators it may come to hold, and its link up, which everything the device sends waits in. It is made of the layout, the link's facts, the settings, the node's number, its two ways out (the node's endpoint and its coordinator endpoint, `Layout::coordinator_of`), its compute side and its storage. The node is then started (`Device::node.start`) with its incarnation, the shards its storage holds and the checkpoints it kept.

Each call into it is an event, given the time it happens (nanoseconds, never going back); the system makes them one at a time, on one thread for the device:

| event | when |
|---|---|
| `Device::message(endpoint, t, m)` | a datagram came to one of its endpoints |
| `Device::tick(t)` | at least every `Node::tick_ns()` |
| `Device::woken(t)` | the time it asked for came (`NodeNetwork::wake_at`) |
| `Node::loaded`, `partial_out`, `sum_out`, `hidden_out`, `done`, `head_made`, `snapshot_ready`, `kv_cache_lost` | the compute side answers (below) |
| `Node::checkpoint_written`, `checkpoint_read_done`, `shard_read_done`, `shard_written`, `rows_read_done` | the storage answers (below) |

## What the system gives it

The three interfaces are in `protocol/io.h`; each call's contract is said where it is declared.

**`NodeNetwork`**, one for each endpoint: `datagram(to, m)` sends one datagram to endpoint `to`, at most `Link::datagram_max` bytes of data after its 64-byte header (`protocol/wire.h`), as UDP does: it may be lost, and nothing is answered. `wake_at(t)` asks for `Device::woken` at `t`; `log` and `trace` take the protocol's lines. The protocol paces what it sends itself (the link up, [protocol.md](protocol.md#in-flight)): the network sends what it is given, as given.

**`ComputeSide`**: the model. `load(shard, epoch)` loads a shard's weights, answered by `Node::loaded`. `compute(job)` computes a step: it answers its partial sums as made (`Node::partial_out`), takes their sums back (`allreduce_in`) and answers what it adds (`sum_out`), what the stage hands on (`hidden_out`) and the step's end (`done`). `head` computes this node's rows of the output head (`head_made`); `snapshot` and `restore` copy a KV cache out and in (`snapshot_ready`); `forget` drops one. `shard_bytes`, `rows_history`, `allreduce_bytes` and `handoff_bytes` say what a layout's shards are made of, which the protocol plans by.

**`NodeStorage`**: the device's storage. Checkpoints are put (`checkpoint_put`, answered by `Node::checkpoint_written`), read (`checkpoint_read`, `checkpoint_read_done`) and dropped; a shard's ranges are read and written (`shard_read`, `shard_write`, `shard_read_done`, `shard_written`) and the shard said stored (`shard_stored`); a step's rows of the tables are read (`rows_read`, `rows_read_done`); the incarnation is kept (`incarnation_put`). What is written outlives the process: a node that restarts is started with what its storage holds.

## The two implementations here

| interface | the runtime | the simulator |
|---|---|---|
| the events | `runtime/node/node.cpp` (one event loop a process: `runtime/loop.h`) | `simulator/cluster/machine.cpp` (an event queue: `simulator/cluster/world.h`) |
| `NodeNetwork` | `runtime/endpoint.cpp` (UDP) | `simulator/cluster/simulated_cluster.h` (`NodeIo`, the simulated network) |
| `ComputeSide` | `runtime/node/compute.cpp` (`RealCompute`, the model on llama.cpp's ggml) | `simulator/cluster/compute.cpp` (`FakeCompute`, a stand-in of the model's timing and bytes) |
| `NodeStorage` | `runtime/node/disk_storage.cpp` (`DiskStorage`, files) | `simulator/cluster/storage.cpp` (`FakeStorage`) |

Both charge a device's time the same way, by the facts in `device/` (its core, its memory, its storage, its link): [compute.md](compute.md) says how.

## Compatibility

The interfaces change as the protocol does, and say nothing of versions. The wire does: a message of another `msg_version` (`protocol/wire.h`) is dropped, so nodes of different builds never take each other's messages.
