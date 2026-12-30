# From the design to the code

## The program's parts

The design is in `protocol/`, all of it and nothing else. The other parts are the surroundings it runs in and the instruments that look at it. Each includes only what lies below it (`tests/layers.py`).

| directory | its part |
|---|---|
| `common/`, `device/` | what every part shares; the small computer and the network that a node stands for |
| `protocol/` | the rules: no input or output, no clock, no model |
| `model/` | the language model on one node, on llama.cpp's ggml; it knows nothing of the protocol |
| `planning/` | how the layers are cut into stages, what a node's memory holds, which times a layout needs |
| `simulator/` | the protocol in one process, on simulated devices; the oracle |
| `runtime/` | `compute-node` and `requester`: the protocol and the model joined in a real process |
| `emulator/` | namespaces, links and cgroups that make processes on one host into nodes on a network |
| `formulas/` | the mathematical model |
| `experiments/` | runs of real processes and what is read of any run; the model against llama.cpp; the playback page |
| `spec/`, `tests/` | the specifications; the unit tests, and the checks of the code's structure |

## Where each rule is

| in the design | in the code |
|---|---|
| **The model** ([`model.md`](model.md)) | |
| stages, shards, homes, who stores what | `protocol/base/layout.h` |
| the names of values; what a node says of itself | `protocol/base/names.h` |
| what a step takes and gives; who produces a value, who may hold it | `protocol/base/graph.h` |
| the order of an all-reduce | `protocol/base/reduce.h` |
| the times and limits, and what follows from them | `protocol/base/settings.h` |
| **Getting a value** ([`values.md`](values.md)) | |
| what a node lacks | `protocol/serving/run_inputs.h`, `protocol/exchange/missing_values.h` |
| who holds it, whom to ask | `protocol/exchange/holders.h`, `fetch_target.h` |
| asking, asking again, putting pieces together | `protocol/exchange/fetcher.h`, `fetch_table.h`, `protocol/transport/pieces.h` |
| answering | `protocol/exchange/provider.h`, `local_values.h`, `reads_for_peers.h` |
| the order on the uplink | `protocol/transport/uplink.h` |
| **Who is there** ([`membership.md`](membership.md)) | |
| records, stamps and echoes | `protocol/membership/peer_records.h` |
| who has failed; the roster; gossip | `protocol/membership/liveness.h`, `roster.h`, `membership.h` |
| who goes to a vacant shard, and when | `protocol/membership/vacant_shards.h` |
| **Requests** ([`requests.md`](requests.md)) | |
| the requester | `protocol/requester/requester.h` |
| headers, the order of requests, their end | `protocol/serving/request_headers.h`, `request_reporter.h` |
| **Computing and recovering** ([`recovery.md`](recovery.md)) | |
| the run, the KV cache, the steps | `protocol/serving/lane.h`, `lane_steps.cpp` |
| the log, and replay from it | `protocol/serving/log.h`, `lane_replay.cpp` |
| the shard and its weights | `protocol/serving/hosted_shard.h`, `stored_objects.h` |
| **The optimizations** ([`optimizations.md`](optimizations.md)) | `protocol/optimize/`, and what that document names |

[`protocol/README.md`](../protocol/README.md) goes on from here. It has every unit of `protocol/`, how a node runs, where each decision is made, and where a new thing belongs. `tests/units.tsv` lists what each unit reads and writes of the others, and `tests/units.py` holds the code to it.

## A way through the code

A node is one loop. To follow it once is the quickest way in:

1. `Node::input` (`protocol/node/node.cpp`) takes one of four things: a datagram, a wakeup, an answer of the compute side, an answer of the storage. It hands it to the unit that keeps what it says. A datagram's fields are handed out in `messages.cpp`.
2. `Node::reconcile` then goes over the whole state in a fixed order. It takes every action that is possible now (`take_next_action`: choose the request, load, pull, start or go on with a step), brings what it says of itself up to date, answers the asks that it has kept, and asks for what is missing.
3. What it does goes out through the three interfaces of `protocol/io/`: the network, the compute side, the storage. Their results come back as inputs.

Nothing is remembered about what an input is supposed to lead to. That is why there is no code for "the reply was lost" or "the peer restarted in the middle": the next reconcile finds the value still missing.

From there, `simulator/cluster/simulated_cluster.h` shows many such nodes put together in one process, and `runtime/loop.h` one of them in a real one.
