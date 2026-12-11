# Computing the model over the nodes

How the system computes Qwen4-35B-A3B Q4_K_M over many small nodes, CPU only, on the ggml of llama.cpp `dd3417b`: the model on one node (`model/`) and a node's compute side (`runtime/compute.h`); [system.md](system.md) is the whole. The model is laid out as G stages of P shards: stage g holds a range of layers, shard (g, k) rank k's slice of every layer of it, and the last stage's shards rows of the output head. How fast: [results/speed.md](results/speed.md), [results/runtime-240-nodes.md](results/runtime-240-nodes.md).

## Correctness

The model follows llama.cpp's graph for this model on the same ggml: the fused hyper-connection ops (run as ops of its own with ggml's arithmetic, faster: [speed.md](results/speed.md#hyper-connection-ops)), the routed experts in `CPU_REPACK`, QSA with its indexer (see Long context below), prompts in pieces of 512 tokens as llama.cpp's ubatch. `experiments.model_check` compares with llama.cpp's tensors and greedy tokens: every saved tensor of the prompt and the first decode steps, with the weights mapped, loaded as a node loads them, and layer by layer.

Summed in another order than llama.cpp's, the numbers round differently, so a run of the runtime is checked against the same split in one process, bit for bit (`model-check --gen`, [experiments.md](experiments.md)).

## Stages

Each stage holds a contiguous range of layers (`model/model.h`, `shard_slice`: the layers divided evenly, the ones left over to the stages between the first and the last) and hands the hidden state (32 KB a token) on to the next stage's nodes of the same rank. Several requests' steps are in the stages at once, and so are a prompt's chunks (`chunks_in_flight`): while one chunk is on stage 3, the next is on stage 2. A node computes one step at a time (no batching).

## Split layers

Below one layer a node (0.47 GiB) a pipeline has no smaller node, and a pipeline is never faster than one node with all the weights. Splitting layers answers both: the P shards of a stage each hold a slice of every layer of its range, and compute each step together.

- A shard holds the Gated DeltaNet's key heads 16/P and the value heads that use them, QSA's query heads 16/P with the one KV head they share (its K, V and cache), 256/P routed experts and 1/P of the shared expert's inner rows; the hyper-connection mixing, the router, the norms, the indexer and the PLE layer every shard holds and computes whole (630 MiB a token in all).
- Two all-reduces a layer, after the mixer and after the experts: every shard's partial sum (8 KB a token) goes to the stage's other shards, and every node adds all P in rank order, so every node of a stage ends a step with the same hidden state, bit for bit.
- A partial sum goes out once, to the stage's multicast address: the switch copies it to the other nodes, where over TCP a node would put P − 1 copies on its own link one after another. One larger than a multicast datagram (a long chunk's) goes to each node of the stage's other shards. One that does not come within `partial_timeout_ms` is pulled by name ([protocol.md](protocol.md)), so a lost datagram costs time, not correctness.
- A layer runs as three graphs cut at the all-reduces; the router's experts come back to the host, which keeps the node's own. Split over 1 shard, the three graphs a layer give llama.cpp's numbers bit for bit, which checks the cut.
- Decode steps and a prompt's chunks of the chunk length keep their graphs (`model/runner.cpp`): every graph is built once for a request's state, place and step shape (the tokens, the cells attention reads, QSA's pooled blocks, the node's experts a token), with an allocator and buffer of its own, and run again with new inputs; what changes from step to step (positions, the cells keys and values go to, tokens, experts) comes in as inputs. Between a layer's graphs only the partial sums and the router's choice go through the host: the next graph reads the residual stream and the mixes straight from the buffer of the one before. Other steps (a prompt's last, shorter chunk) build their graphs each time and carry those values in buffers of the node's own.
- A request's kept graphs are of its latest shape (the older ones go as it grows, its chunks' at its first decode step) and go with its state. A node keeps at most the plan's `graph_cap` of them (16 MiB unless the plan says otherwise, `GRAPH_CAP` in `model/runner.h`: a request's decode graphs take 1.1-2.5 MiB, a prompt's chunk graphs 6-8 MiB, at 14 x 16 shards; `experiments.run` gives a duo256m node 16 MiB and a node on the host no cap, `--graph-cap`): room is made from the requests idle since the one asking last stepped, and a request whose graphs do not fit beside the others' builds them each step. A node of many layers, where one request's graphs of a kind are over the cap alone (2 x 2 shards: decode graphs 23-57 MiB, chunk graphs 67 MiB), keeps none of that kind. The node's `steps:` line gives the graphs kept, their bytes and the most, and how many were built, run again and evicted.
- ggml's repacked expert product (CPU_REPACK `mul_mat_id`) computes wrong results when a token lists the same expert twice, which llama.cpp never does; a node pads a token's experts with ones it does not use that the step's other tokens do, so that no expert is read for the padding alone.

## Several requests on a node

Each request with a state on a node has a thread of its own, and the node's CPU is held by one of them at a time, taken in turn. A step that reaches an all-reduce gives its partial sum to the protocol, gives up the CPU and waits for the sum; meanwhile another request's step is computed. That is all that keeps several requests from waiting on each other in a circle: two nodes of a stage, each holding its CPU in a different request's step, would otherwise each wait at an all-reduce for the other's partial sum. A node of stage 0 keeps the requests in their prompt at once to `n_pre` (a prompt's chunk is the most a node holds for a request).

## The output head

The last stage's shard k also holds rows [V k / P, V (k + 1) / P) of the head. A step whose head runs (a prompt's last chunk, a generated token's step) has one more all-reduce: each shard's partial sum is its best token and that token's logit, and the best of them is the step's token: the same token as greedy sampling over all logits, so every token still equals llama.cpp's.

## Long context

QSA, the model's attention in 10 of its 40 layers, keeps 2048 positions a token: an indexer (4 heads of 128) scores every block of 4 positions with a pooled key, the 512 best blocks and the token's incomplete block stay visible, a mask hides the rest. The model computes it as llama.cpp does: the raw and pooled indexer keys cached in f16, `ggml_lightning_indexer`, `ggml_top_k`, `ggml_top_k_mask`, and the cache padded to 256 positions.

## A node's state

A request's state on a node (`State`, `model/model.h`) is saved whole, for a snapshot given to a node of the same shard or a checkpoint, and loaded on a node of the same layers, shard and context: of the tensors with a cell a row, only the cells used. A node of 14 stages of 16 shards with an attention layer holds 268 KiB and 1344 bytes a position used.

## Nodes as devices

The emulator caps a node's memory bandwidth and memory, and shapes its link, but cannot slow its CPU. Graph ops on small tensors, graph building and the host's work would run at the host's speed, so a node pads its CPU work to the device's (`model/pad.h`; the plan's `pad <ops> <sw> <GB/s>` line, from `emulator/devices.py`):

- How much slower: from published benchmarks, as none of the devices is at hand (`emulator/devices.py` gives the sources). A Milk-V Duo 256M's one Cortex-A53 core at 1 GHz: 22.4 times slower than a host thread, for graph ops and for the rest.
- How: work taking t of a thread's CPU on the host has to take ratio × dilation × t of wall clock, so the node waits (ratio × dilation − 1) × t more. Graphs run op by op (the same numbers, bit for bit); after each op other than a product reading weights the node spins for the padding, after taking off the time the op's data takes from memory when it does not fit a core's cache (512 KB). Building graphs and handling results are padded too. Not padded: the protocol's own work, the network threads, the kernel's network work.
- Memory-bound time (products reading weights, ops on data beyond the cache) is left to resctrl's cap, which stands for the device's bandwidth ([results/emulator-checks.md](results/emulator-checks.md)).
- Slept rather than spun (`pad ... sleep`, `CpuPad::sleep`): the node computes at the host's speed, uncapped, and adds up when each op would be done on the device: a product reading weights the longer of its CPU time and the bytes it reads at the device's bandwidth (`MUL_MAT_ID` only the experts chosen), other ops their CPU time less the host's own time reading memory, padded, plus their data's time from the device's memory beyond the cache (the bytes they touch: `GET_ROWS` the rows asked for, `SET_ROWS` the rows written). Both ways pad the same work: a thread's CPU counts from when it takes the step up again after an all-reduce, as the Runner and its padding are shared by its requests' threads. Before a partial sum goes out and at a step's end it sleeps until then, its thread free meanwhile, so that many nodes can share a thread. Woken after that moment, it counts the difference as late (`StepTimes::late`; the node's `steps:` line). On 7 threads of one CCD, 240 nodes decoding (one stage at a time) were late 0.12% of their computing time; a full pipeline of a 256-token prompt, every stage at once, 21%: the threads overloaded and the CCD's memory at about 49 GB/s.
