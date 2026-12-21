# Computing the model over the nodes

This page explains how the nodes compute Qwen4-35B-A3B (Q4_K_M) together, using only CPUs and the ggml library of llama.cpp (commit `dd3417b`). It covers the model on one node (`model/`) and a node's compute side (`runtime/node/compute.h`). [system.md](system.md) gives the whole system; how fast it runs is in [results/speed.md](results/speed.md) and [results/runtime-240-nodes.md](results/runtime-240-nodes.md).

A quick reminder of the layout: the model is cut into G **stages** of consecutive layers, and each stage's layers are split P ways into **shards**. Shard (g, k) holds the k-th share of every layer of stage g. Every shard also holds a range of the output head's rows.

## Correctness

The model computes exactly what llama.cpp computes for this model, on the same ggml. A few operations are written as ops of our own because they are faster that way (the fused hyper-connection ops, see [speed.md](results/speed.md#hyper-connection-ops), and the PLE layer's convolution), but they produce the same bits. The routed experts use llama.cpp's repacked CPU format (`CPU_REPACK`), the attention is QSA with its indexer (see [Long context](#long-context)), and prompts are cut into ubatches of 512 tokens as llama.cpp does.

`experiments.llama.model_check` checks this against llama.cpp: every saved tensor of the prompt and of the first decode steps, and the generated tokens, layer by layer.

There is one catch. When a layer is split, its partial results are added in a different order than llama.cpp adds them, and floating point rounds differently. So a distributed run is checked bit for bit against the **same split computed in one process** (`model-check --gen`, see [experiments.md](experiments.md)).

## Stages

Each stage holds a contiguous range of layers (`shard_spec` in `model/shard.h`). It hands the next stage what that stage starts from, to the node of the same rank. With one node a stage, that is its hidden state (32 KB per token), at the step's end. With several, the stage's last all-reduce (its last layer's experts) is not added on the stage: each node hands on the layer's residual and its weights for the combine (16 bytes per token more) as soon as it has them, then gives its partial sum of the all-reduce and ends its step; the next stage adds the partial sums as its step's first all-reduce, and combines the sum before its first layer (`StagePlan::handoff`, `handed_in`; [the protocol's handoff](protocol.md#the-handoff)). The sums and the combine are the same, bit for bit, on another node. `model-check`'s layer-by-layer check of a split computes each layer alone, its hidden state whole in and out as the reference has it, so it keeps the handoff off (`ModelShard::handoff`).

**How the layers are divided.** The two kinds of step behave differently:

- A **decode step** (one new token) goes through the stages one after another. Its time is the same however the layers are divided.
- A **prompt** is cut into chunks, and the chunks go through the stages as a pipeline: while one chunk is on stage 3, the next is on stage 2. The prompt therefore moves at the pace of its slowest stage.

So the division is chosen for the prompt: among the divisions whose heaviest node fits in memory, take the one whose slowest stage handles a chunk fastest (`divide_layers` in `model/costs/layer_costs.h`; the runtime and `model-info` use it).

**A stage's pace** is mostly its reads and its all-reduces, and is reckoned so: what its memory takes to read what a chunk reads a token, at the device's bandwidth, and what its chunk's all-reduces take by the network's cost rule (`device/network.h`; `CostItem::allreduce_ms`). A layer has two all-reduces where its hyper-connection mixes are whole, six where they are split, and the PLE layer one more where its products are split ([below](#when-a-weight-is-worth-splitting)). With whole layers (one node per stage) there are no all-reduces, and the bytes read alone set the pace.

When divisions are equally fast, the one that reads least per token wins, then the one with the lightest heaviest node, then the one with the most even reads. When no memory limit is given, the question becomes "what is the least memory this layout needs", and the lightest division wins.

**Results.** At 20 × 16 with 200 MiB every stage gets two layers. At 14 × 16 the stages get 2, then 3 (twelve times), then 2; at 24 × 8 the PLE layer gets a stage of its own.

A node computes one step at a time; there is no batching. Several requests' steps, and several chunks of one prompt (`chunks_in_flight`), can be in the stages at once.

## Split layers

Why split layers at all? A pipeline cannot use a node smaller than one layer (0.47 GiB), and a pipeline is never faster than one node holding all the weights. Splitting each layer over the P shards of a stage solves both: the nodes are smaller, and they work on every step together.

### What a shard holds

| part of a layer | what each of the P shards holds |
|---|---|
| Gated DeltaNet | 16/P of the key heads, and the value heads that use them |
| QSA attention | 16/P of the query heads, plus the one KV head they share (its K, V and cache) |
| routed experts | 256/P of the experts |
| shared expert | 1/P of its inner rows |
| hyper-connection mixes and the router, where split | the columns or rows for its share of n_embd (`embd_share`), in each stream |
| PLE layer's two products, where split | its share of the key's and the value's rows |
| norms, the shared expert's gate, QSA's indexer, the PLE convolution, and what is not split | the whole thing (28 MiB per token in all, besides the families not split) |

### When a weight is worth splitting

Whatever every shard holds whole, every node must read whole at every token. Splitting a weight saves that read but adds all-reduces to put the results together. So two families of weights are split only where the read they save a node at a decode step takes longer than the all-reduces they add (`choose_splits` in `model/costs/splits.h`): the time to read is the bytes at the device's memory bandwidth, the time of an all-reduce is the network's cost rule's, the one the protocol sends it by (`device/network.h`: its busiest node's link and core, and a trip a round). Every node chooses alike, from the plan's link, settings and device; the budget prints the choice (`splits:`), and the run's reference is computed split the same way. The heads, the experts and the shared expert are always split.

- **The four hyper-connection mixes and the router.** Split, a mix's projection down (4.1 MiB per layer for the FFN, 2.2 MiB for the attention) works on each stream's RMS norm, which every node computes whole: each node's columns give a partial sum of the projection, added before the mix up uses them. A mix's projection up (4 MiB for the FFN, 2.1 MiB for the attention) then gives each node its share of the mixed stream, and an all-reduce puts the shares together; the FFN's goes with the router's partial logits, since the experts need the whole input anyway. That saves a node 13.4 MiB of reads a layer and adds four all-reduces. Whole, each node mixes the streams in full and takes the router's logits itself, as one node would.
- **The PLE layer's two products** (key 17 MiB, value 4.25 MiB, read by every node of its stage at every token). Split, a node's rows of the key give its share of each stream's key. The norm and the dot product with the query need the whole stream, so each node sends, per stream, the sum of its key's squares and of its products with the query (two floats per stream), added in the same all-reduce as the value's shares. That saves about 20 MiB of reads and adds one all-reduce.

On the study's network (20 Mbit/s up, 100 down, 20 ms one way, no multicast) and the compute node's 0.5 GB/s, at 16 shards a stage an all-reduce takes a trip at least: the mixes' four take about 131 ms of a decode step against the 28 ms of reads they save, so the mixes and the router stay whole; the PLE products' one takes about 27 ms against 42 ms, so they are split. (On a rack's network, where a small all-reduce took about 2 ms, both families were split: a token at 14 × 16 went from 3.0 s to 2.0 s with the mixes.) `model-info --layouts` prints each layout's choice.

### The all-reduces

A layer has two all-reduces: after the mixer and after the experts. Where the PLE products are split the PLE layer has one more before them, and where the mixes are split a layer has four more (a stage's plan, `StagePlan` in `model/step/stage_plan.h`, lists them with their sizes, which a node tells the protocol before any shard loads, so that every node tells alike whether one goes in slices: `ComputeSide::allreduce_bytes`). With the mixes split they are, in order:

1. the attention mix's projection down;
2. the mixer's input, put together from the nodes' shares (an all-gather);
3. after the mixer;
4. the FFN mix's projection down;
5. the FFN's input, put together like the mixer's, plus the router's logits;
6. after the experts.

A step's all-reduces are numbered in order (`Subgraph::ar_number`), at most 255, since a value's name holds the number in one byte.

**What a node sends.** A partial sum has two parts: the node's **own** bytes (its share, which the others take as they are) and the part to be **added**. The added part can be sent in P slices: slice s goes to the nodes of rank s, which add slice s of all P partial sums and send that slice of the total back (a reduce-scatter, then an all-gather). Every node adds in rank order, so every node of the stage ends the step with the same hidden state, bit for bit.

Slicing costs one more network trip and takes a node's core more datagrams, so it is used only where it ends the all-reduce sooner on its busiest node, by its link's bytes, its core's datagrams and the trips ([protocol.md](protocol.md#slices)). At 20 × 16 on the study's network a decode step's all-reduces go whole in one trip (a node's partial sum 2 KB a token, the PLE layer's 136 bytes): a trip more costs more than the slices save on the links. A prompt's chunk's go in slices (16 KB a node), and so does its handoff. With 2 shards per stage nothing is sliced. Putting the shares together this way, instead of summing them among zeros, took a token from 2.04 to 1.92 s and a 128-token prompt from 12.88 to 11.68 s, and sent a third fewer bytes (at 14 × 16, on a rack's network, with the mixes split).

**On the network.** A value goes from its sender to each node that takes it, one copy after another on the sender's link up: the network has no multicast, so a value that goes whole to the P − 1 other nodes of its stage takes the sender's link P − 1 times its bytes, and the link up is the slower one (20 Mbit/s against 100 down). Values larger than a datagram (`datagram_max`, 1168 bytes: one IPv6 packet within the least MTU) go in pieces of one IP packet each (`protocol/pieces.h`). A lost piece costs time, not correctness: it is pulled again by itself, at once if a later piece has arrived, otherwise after `missing_timeout_ms`. A value in pieces pushed from one node carries a parity piece, which rebuilds any one lost piece; a value of one datagram has none ([Parity](protocol.md#parity)).

**Adding.** When a node has every partial sum, the step waiting at that all-reduce adds them as soon as it gets the CPU again. The adding is the step's own work, charged like the rest of it (`Communicator::finish`, `RealCompute::slice_sum`), not the protocol's.

### The PLE convolution

The PLE layer has a depthwise convolution over its 8192 channels, with 4 taps 3 positions apart. llama.cpp computes it as im2col followed by a product of 4-long rows: one tiny dot product per channel and token. That took stage 0's node 31 ms of each 8-token chunk and 5.5 ms of each decode step. Our own op (`ModelOps::ple_conv`) takes 3.4 and 0.9 ms and allocates nothing. It converts inputs to BF16 with ggml's conversion and adds the four products in the same order as ggml's dot product, so its bits are llama.cpp's (`model-tests` and `model-check` check this).

### Graphs

A layer runs as five ggml graphs with its mixes whole, seven with them split, cut at the all-reduces and at the router's choice of experts: the subgraphs of the stage's plan (`model/step/stage_plan.h`), which the node walks in order. The split PLE layer runs one more graph. On a single shard (P = 1) the five graphs run with nothing to add between them, and give llama.cpp's numbers bit for bit, which checks the cut. (On a single shard the PLE layer is not split: its split score rounds differently from llama.cpp's.)

**Kept graphs.** Building a graph costs time, so a graph is kept and run again with new inputs when the next step has as many tokens (`model/run/runner.cpp`, `GraphCache` in `model/run/graph_cache.h`). The protocol tells the compute side whether that is the case (`StepJob::again`). Decode steps keep their graphs, and so do a prompt's chunks of equal length: a prompt of two 8-token chunks reuses the first chunk's graphs, while one of 8 and 7 tokens does not. Whatever changes between steps (positions, cache cells, tokens, experts) comes in as inputs. Between a layer's graphs only the all-reduces' values and the router's choice go through the host; the next graph reads everything else straight from the previous graph's buffer.

A request keeps the graphs of its latest shape only. A node keeps at most `graph_cap` of them (16 MiB unless the plan says otherwise, `default_graph_cap` in `model/run/graph_cache.h`). A request's decode graphs take 1.3–2.3 MiB and a prompt's chunk graphs 5.0–7.1 MiB at 14 × 16. When the cap is reached, room is made from idle requests; a graph that still does not fit is run once and freed. A node whose graphs of one kind exceed the cap on their own (for example 2 × 2, with decode graphs up to 54 MiB) keeps none of that kind. The node's `steps:` log line reports what was kept, built, reused and evicted.

### A ggml quirk

ggml's repacked expert product (`CPU_REPACK` `mul_mat_id`) gives wrong results when one token lists the same expert twice, which llama.cpp never does. A node pads a token's expert list with experts that the step's other tokens use anyway, so that no extra expert is read.

## Several requests on a node

Each request on a node has its own thread, and only one of them holds the node's CPU at a time. When a step reaches an all-reduce, it hands its partial sum to the protocol, gives up the CPU and waits; meanwhile another request's step can compute. This is what prevents deadlock: otherwise two nodes of a stage, each busy with a different request, could each wait at an all-reduce for the other.

The shard's model is reached only with the CPU held (`ShardSlot::with_cpu` in `runtime/node/shard.h`): the holder gets it through what it holds (`Held`), lets the CPU go for a wait at an all-reduce and takes it again when the wait ends (`Held::without`), and gives it to a step that goes first mid-graph (`Held::yield`). The wait itself (`AllreduceHandoff` in `runtime/node/allreduce_handoff.h`) takes only what is for it: a sum or partial sums of the same KV cache, step and all-reduce, and slices of partial sums to add meanwhile; whatever comes before it begins or after it ends goes, and a forget, restore or load asked after the step ends the wait with nothing. A step keeps the stage's plan it began with (`Runner::plan`, a shared snapshot), whatever changes after.

**Who goes next.** Every node uses the same order (`step_claim` in `protocol/io.h`, used by `CpuTurns` in `runtime/node/cpu_turns.h` and by the simulator): steps with fewer tokens first (a decode step before a prompt chunk), then the lower request number. A step lets go of the CPU mid-graph, after its current op, when a step that goes first is waiting (`CpuTurn` in `model/run/runner.h`). Because all nodes of a stage use the same order, they work on the same request at the same time, and their all-reduces are not held up.

Loading a shard goes before every step. Stage 0 limits how many requests are in their prompt at once (`prompts_at_once`).

## The output head

The output head turns the final hidden state into a score for every word of the vocabulary. Its rows are spread over all S shards: shard q holds rows [V q / S, V (q + 1) / S) (`head_rows`). The last stage's nodes also hold the mix that produces the head's input.

A step that needs the head (a prompt's last chunk, or a generated token) has one more all-reduce, across every shard (`HEAD_ALLREDUCE`):

1. The last stage computes the head's input and sends it to every other stage. Each stage receives it from a **partner**, the last stage's shard of matching rank (`head_from`).
2. Each shard scores the words in its rows and finds its best word and that word's score. Nodes outside the last stage do this between their own steps (`ComputeSide::head`).
3. Each shard sends its best to its partner. The partners' all-reduce picks the best of all; on a tie, the lowest word number wins. This is exactly greedy sampling over all scores, so every token still equals llama.cpp's.

A node of the last stage that already knows the step's token (from the coordinator or another node) skips the head entirely.

Before, only the last stage held the head, and each of its nodes read 32 MiB of head rows per token. Spreading the head over every shard took a token from 1.90 s to 1.81–1.84 s at 14 × 16.

## Long context

QSA, the model's attention in 10 of its 40 layers, lets each token see 2048 positions. An indexer (4 heads of 128) scores every block of 4 positions with a pooled key; the 512 best blocks and the token's own unfinished block stay visible, and a mask hides the rest. The model computes it exactly as llama.cpp does: the raw and pooled indexer keys cached in f16, `ggml_lightning_indexer`, `ggml_top_k`, `ggml_top_k_mask`, and the cache padded to 256 positions.

## A node's KV cache

A request's KV cache on a node (`KvCache` in `model/kv_cache.h`) is saved whole, either as a snapshot given to another node of the same shard or as a checkpoint. Saving or restoring it takes the CPU in its request's turn, its bytes read and written at the device's memory bandwidth (`device::copied`; the simulator charges the same), and does not let the CPU go midway: it is one copy between two steps of its request (11.6 ms at a full context on the compute node), which can hold up only another request's step. It can be loaded on any node with the same layers, shard and context length. Only the cache cells in use are saved. At 14 × 16, a node with an attention layer holds 268 KiB plus 1344 bytes per position used.

## Memory

A node's memory is a hard limit: 200 MiB for the compute node of the study (whose performance is close to a Milk-V Duo 256M's). So everything a node holds has a bound computed from the plan, and the node stays within it while it runs (`runtime/node/budget.h`). A plan whose heaviest node does not fit is refused before anything starts: `experiments.run` asks `model-info --budget` (the answer is the run's `budget.txt`), and a node whose budget does not fit refuses to start (its log's `budget` line).

### What a node holds

| item | what it is | how it is bounded |
|---|---|---|
| weights | the node's share of its stage's layers and of the head | as the loader allocates them (`held_bytes`) |
| KV cache | one request's | for `ctx` positions (2048 by default) |
| values kept | what the node made, until the low watermark is `retention_chunks` chunks and `retention_steps` steps past it (retention) | by the values' sizes, which the model gives |
| values in flight | what it made for the chunks in flight, their inputs arriving in pieces, the partial sums of the all-reduce under way | by `chunks_in_flight` and the values' sizes |
| graphs | the kept graphs | measured (below), at most `graph_cap` |
| network | socket buffers and messages being written or read | each by its own limit (below) |
| checkpoints | checkpoints waiting to be written and copies coming in, one being written, one KV cache being saved or read back; a node that sends copies to nodes off its shard, the two checkpoints it gives | one per stored shard at a checkpoint step: a copy is taken only if it fits under that cap; a node gives two checkpoints at most at once |
| scratch | a step's working memory besides the kept graphs | measured (below) |
| fixed | the rest of the process | measured: 2.5 MiB |
| page tables | the kernel's tables for all of the above | a 512th of it, plus 72 KiB |

A few items need more explanation.

**Tables.** The two tables read a few rows at a time (the token embeddings, 0.5 GiB, and the PLE n-gram table, 10.7 GiB) are not in memory: they sit in the storage of the nodes of the stage that reads them (`Layout::table_stages`). Stage 0 holds both at 20 × 16 and at 14 × 16; at 24 × 8 the PLE layer's own stage holds the n-gram table. A node of such a stage without its own copy asks another node for each step's rows.

**Chunks in flight and chunks kept.** The more chunks of a prompt are in flight, up to one a stage, the faster a deep pipeline runs, so the budget first picks the most chunks in flight (up to the settings': one a stage) with which the heaviest node fits, keeping one chunk. Then it picks the most chunks kept (up to 16) that still fit. The chunks kept are also the spacing of a prompt's checkpoints ([protocol.md](protocol.md#checkpoints)). Every node computes the same budget from the plan, so all shards take their checkpoints at the same steps.

**Graphs and scratch are measured, not estimated.** The budget builds every graph a step would build, exactly as the step builds it, on a model made of metadata only (`model/costs/graph_sizes.h`: `Sizing`, `Model::describe`), and sizes each with ggml's allocator. It considers the longest context, every count of experts a token may have on the node, and every count of QSA blocks a step can complete. So the budget charges what the graphs actually take, and stays right as the graphs change. A stage of two layers at 20 × 16 needs 14.1–14.6 MiB of graphs; a stage of three at 14 × 16 needs 20.9 MiB and is charged the 16 MiB cap. The scratch holds the largest graph's buffer, one graph refused by the cap, the values carried between graphs when none is kept (`CarryBuffer`), the table rows of this chunk and the next, and the head's graph.

**Network.** Each has its own limit, whatever the network's size:

- UDP socket buffers, which must fit the device's socket limits (`socket_max`: 4 MiB each way in the OS image the device spec assumes, where a stock Linux kernel allows 208 KiB). To send, two segments of the link up (46 datagrams at 20 Mbit/s: as many of the smallest as two segments carry, and two more): everything a device sends waits in the protocol's link up, which lets it go a segment at a time ([protocol.md](protocol.md#in-flight)), so a node's socket asks 52992 bytes, the same at 321, 961 or 1601 nodes. To receive, what may come unasked at once by the value graph (a chunk's input from the stage before with every shard's partial sum of its handoff, the stage's other partial sums of one all-reduce, the head's), the link down's window at the longest round trip (what the node asks in pieces), a chunk's rows of the tables (any node may be put on a stage that reads tables it does not hold), and 128 datagrams besides: at 20 × 16, 3.23 MB, whatever the nodes a shard has. A socket's buffers count in the node's memory (the kernel charges twice what is asked), so the limit bounds what one socket may ask, not what a node takes. A plan that needs more is refused, and a node whose host does not grant the buffers refuses to start (`udp_bufs_short`).
- the datagrams held until the device's core has sent them ([The core's network work](#the-cores-network-work)): at most what the send buffer holds.
- a shard's ranges ([protocol.md](protocol.md#shards)), two at a time: two coming of each of the holders it pulls of at once and two waiting to be written, and two it gives; about 120 KB each at 20 Mbit/s up.
- on a stage that reads tables, a chunk's rows of them twice (coming, and given the compute side) on a node that does not hold them, and two more read for others on one that does ([protocol.md](protocol.md#tables)).

**Loading.** While loading, a node holds its weights, the loader's buffers (windows of at most 4 MiB), its network, and 3 MiB besides. Its budget is the larger of loading and running.

### The budgets of four layouts

`model-info --layout MODEL G P [--memory MIB] [--socket-max RMEM,WMEM]` prints a layout's budget, item by item and stage by stage; `--layouts` prints every layout's, each with what it splits, a decode step's time by the network's cost rule and whether it fits, and last the fastest that fits. With the default settings and 200 MiB, in MiB:

| layout | heaviest stage | chunks in flight | chunks kept | weights | KV cache | kept | in flight | graphs | network | checkpoints | scratch | fixed | page tables | running | loading | of 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 x 16 | layers 38-39 | 20 | 16 | 100.2 | 2.8 | 10.1 | 17.6 | 14.6 | 7.9 | 8.3 | 3.8 | 2.5 | 0.4 | 168.0 | 115.7 | fits by 32.0 |
| 20 x 16, five shards stored | layers 38-39 | 20 | 16 | 100.2 | 2.8 | 10.1 | 17.6 | 14.6 | 7.9 | 24.9 | 3.8 | 2.5 | 0.4 | 184.6 | 115.7 | fits by 15.4 |
| 14 x 16 | layers 2-4 | 14 | 7 | 136.6 | 2.9 | 6.2 | 14.8 | 16.0 | 7.8 | 8.7 | 3.8 | 2.5 | 0.5 | 199.7 | 152.1 | fits by 0.3 |
| 40 x 4 | layer 39 | 36 | 1 | 144.4 | 2.6 | 1.3 | 24.4 | 7.8 | 4.7 | 7.9 | 3.8 | 2.5 | 0.5 | 199.9 | 157.6 | fits by 0.1 |

- **20 × 16** fits with all 20 chunks in flight and keeps all 16, its stages of two layers each; with five shards stored on each node too, at 184.6 MiB: the checkpoints item is 24.9 MiB (five waiting to be written or coming in, two being given, two more).
- **14 × 16**: every node holds each of its layers' mixes and router whole ([When a weight is worth splitting](#when-a-weight-is-worth-splitting)), so a stage of three layers, with all 14 chunks in flight, keeps 7 of the 16 the settings allow: a prompt takes a checkpoint every 7 chunks. With five shards stored on each node it does not fit (by 1.7 MiB, with one chunk in flight).
- **The fewest nodes** that fit 200 MiB are 160 (40 × 4, a layer a stage), then 168 (21 × 8) and 176 (22 × 8). By `--layouts` (a node a shard) on the study's network, a decode step is fastest, of those that fit with one shard stored, on 40 × 4 (about 5.95 s a token), then 21 × 8, 22 × 8, 14 × 16 and 15 × 16 (6.2 s); of 16 shards a stage, the fewer the stages the faster (the reads and the all-reduces are the same whatever the division, and a stage more adds a hand-on), while fewer shards a stage make each all-reduce cheaper (a node sends to P − 1 others). With five shards stored, which surviving many failures takes, of the layouts of up to 320 nodes 40 × 4 (about 5.95 s, with 11 chunks in flight and one kept), 20 × 16 (6.2 s) and 40 × 8 fit. The fewest nodes is not the fastest: see [results/fewest-nodes.md](results/fewest-nodes.md).

### How the budget was checked

**Graphs, to the byte.** `pad-bench --graphs` prints every graph a node kept after each step, and after the run the same graph as the budget measures it. Over seven shards of different layouts, a 496-token prompt to the end of a 512-position context and 15 decode steps, all 21418 kept graphs matched the budget's measure exactly. Nodes kept at most 5.1–8.0 MiB where the budget allows 8.5–20.7: a real request's routing uses only some of the expert counts the budget must allow for.

**Memory, against a real peak.** `pad-bench` holds the weights, the KV cache, graphs, a step's scratch and the fixed part. Run in a cgroup of its own, its peak memory stays under that part of the budget: over five shards of three layouts (14 × 16's first, second and last stage, a 24 × 8 and a 20 × 16 stage), with the 16 MiB graph cap and with no graph kept, by 2.2–2.7 MiB with graphs kept and by 0.9–1.4 MiB with none.

These runs found two things a node held that no item counted, both now fixed: the PLE convolution's temporary copies (0.92 MiB per chunk; now on the stack), and an allocator kept with each kept graph (about 13 KiB each; now a kept graph keeps only its own buffer, see `BuiltGraph`). A step's short-lived allocations come from malloc's heap, which keeps what was freed in it (5.6 MiB on 14 × 16's first stage after loading, 3.4 MiB in use), so each page a step touches there stays resident. To keep those pages few, what a step needs again and again is made once and kept: the CPU backend's thread pool (`CpuBackend`), a step's host vectors and the buffers that carry values between subgraphs (`Runner`). A prompt step on that stage then touches about 42 pages (0.16 MiB) of the heap. No item counts them; the margin above covers them. The loading bound was not measured again (the loader did not change).

**Memory in a real run.** Each node logs `memory at its most` whenever its resident memory has grown a MiB past what it last logged. The line gives the resident memory, the items it can count as they are (values kept, values coming in pieces, graphs kept, datagrams held to go later), and malloc's own numbers: bytes in use, of them in blocks of their own pages, and free bytes it keeps in its heap. So a node killed at its limit has said what grew. On a host that could not keep up, 448 nodes of 14 × 16 two a shard, the first such lines found one more thing no item counted. A KV cache given carried every value its giver kept, up to 27 MB, and giver and taker each held two copies of them at once. That was a jump of 40–45 MiB, and seven nodes were killed. A KV cache now carries the KV cache alone ([protocol.md](protocol.md)), as the checkpoints item counts it.

## Nodes as devices

The emulator gives each node the device's memory limit and network link, but it cannot slow down a CPU or a storage card. Left alone, graph ops, graph building and the host's work would run at the host's speed, and the model's files would be read from the host's disk. So each node **charges itself** the time each of the device's resources would take, and sleeps until that time has passed (`model/run/pad.h`, `device/spec.h`). The device's numbers come from the plan (`pad`, `cache_kib`, `core`, `storage_mbs`, `storage_ms` lines); no device number is in a run's code. Every device is in one table, `device/spec.h`, by its facts: its core as a host core's clock, its memory's bandwidth, its cache, its storage, a node's memory and socket limits; its core's costs are worked out there from what was measured on the host. `model-info --device NAME` writes a device's lines (`device_lines` in `runtime/run_plan.cpp`, beside the reader), which `experiments.run` copies into the plan; the simulation's device and the unit tests' is the same table's compute node (`duo256m()`).

| resource | how it is charged |
|---|---|
| CPU | the node's own work takes `ratio` times what it costs a host thread with an idle core, by the instructions it retires and a table calibrated once per run; the compute node's core is a host core at 0.25 GHz, so `ratio` is the host's clock over that: 17 with the cores locked at 4.5 GHz (`emulator/freq_lock.sh`; the run reads the lock, `host_clock` in `emulator/host.py`, and logs it; unlocked, it takes the host's highest clock, 5.49 GHz, and its device time is relative) |
| network work | the kernel's by a fixed cost a datagram in and out, the protocol's by the instructions it retires, on the same one core (below); the compute waits behind it |
| matrix products | by a table calibrated once per run, not by the CPU they happen to take (below) |
| memory | bytes not in the core's 2 MiB cache come from memory at the device's bandwidth (0.5 GB/s) |
| storage | one for the device, everything that reads or writes it in turn: each read or write waits the latency, then its bytes at the device's rate (microSD: 0.5 ms and 20 MB/s) |

### CPU

The node's own work is charged: graph ops, building graphs, setting inputs and reading results, adding partial sums, picking the head's best word, saving and loading a request's KV cache. Work that takes t of a host thread, its data in the core's cache and the core's other thread idle, takes `ratio × t` on the device's clock (in a dilated run, f times slower than the host's: [emulator.md](emulator.md#time-dilation)), so the node waits the difference. t is not the thread's CPU time this time, which grows with whatever else the host is doing: a matrix product's is its table's ([below](#matrix-products)), any other work's its instructions times what such an instruction costs ([Other ops](#other-ops)). The protocol's work and the kernel's network work are charged apart, on the same core (below).

The kernel's work that stands in for the device's storage is not compute either: a table row's read is charged as storage, and no graph op may read from a memory-mapped file (a node whose weights are mapped stops at its first graph).

### The core's network work

The device has one core, and its kernel's network work and its protocol run on it as well as the compute. On the host they would run free on other cores. So that work is charged too, as **high** work, which runs first come, first served and before any compute (the device's kernel takes a datagram before any thread runs, and the protocol's thread, woken by it, preempts the computing one); the compute is **low** work, which runs only when no high work does (`device/core.h`, `CoreTimeline`). It is charged in two parts, the kernel's by a fixed cost a datagram and the protocol's by the instructions its code retires (`CoreCosts`, the plan's `core` line, worked out in `device/spec.h`):

| charged | host | compute node |
|---|---|---|
| the kernel receiving and reading a datagram | 1.09 µs | 23.9 µs |
| the kernel sending a datagram (once to each node it goes to) | 0.48 µs | 10.5 µs |
| an instruction of the protocol's code | 0.8 cycles | 3.2 ns |

The kernel's were measured on the host (plain veth, the runtime of 12-16), taken as at its highest clock (5.49 GHz) and scaled to the node's 0.25 GHz core as the compute's are: that the kernel's code is as many times slower on the device is assumed, not measured. The protocol's are counted: on a node the runtime counts the instructions of each event of the protocol on its loop's thread (`device/clock.h`, `ThreadCounters`: the host's counter of the thread's instructions in user mode), and an instruction takes the device's core what it takes a host core at 0.25 GHz: the host's cycles an instruction of the protocol's code, 0.8 at the target layout (0.75–0.94 as the host was busier), over 0.25 GHz. A node whose core is charged does not start where the host counts no instructions (`kernel.perf_event_paranoid` above 2). Counting instructions, not the host's time, keeps the host's load out of the device's time, as for the compute's other ops ([Other ops](#other-ops)).

Where the work is reckoned before it is done, in the protocol's own decisions (an all-reduce in slices or whole, [protocol.md](protocol.md#slices); a poll round), a message stands for its average, 10100 instructions at the target layout (32 µs; 56 µs a message taken in, with the kernel's). The simulation's time cannot hang on the host's counts: it charges each input of the protocol its kind's average on the layout, a layout's profile's counted on it ([simulation/](simulation/README.md)).

What it comes to, as the simulation counts it (`simulate --protocol-cost`) at 20 × 16 (641 nodes, the model's profile, a quarter of them killed at 30 s): the protocol takes 7.9% of a device's core on average, 18% on the busiest (with none killed, 7.1% and 9.8%). A tick (60 a second: 40, and the wakes at a decision's time) takes 387 thousand instructions, a message 8600, the compute's or the storage's answer 194 thousand, a wake that only sends what waits for the link up 2600. Most of it is the protocol looking, each tick, at what each step waits for, so it grows with a stage's width, the partial sums a step waits for, not with the count of nodes: a tick takes 35 thousand instructions at 3 × 3, 250 thousand at 10 × 16 and 270 thousand at 20 × 16 (the made-up model's times, no fault). A full datagram takes about 100 µs of the link down (100 Mbit/s) and 500 µs of the link up (20 Mbit/s): taking datagrams in at the link's rate keeps the core 56% busy, sending 2%.

On a node (`runtime/device.h`, `HostDevice`): a datagram is read only once the core has done the work charged before it (the next stays in the socket, as the device's kernel queues it); every other event of the protocol (a tick, a wake, the compute's and the storage's answers, a message to itself) waits for the core too, in the order the events came; an event's work goes on the core as it goes: what it did before each datagram it sends, then the datagram's sending, and the rest at its end; a datagram leaves once the core has sent it (held until then, released at most 0.5 ms early). Each event is at the time it began on the core, not at the host's time the loop got to it: a datagram when it reached the node (the kernel's stamp) or when the core was free, if later; another event when it came or when the core was free. What it charges goes on from there. The loop wakes a little late for each datagram it waits on the core for; were the charge taken from when it ran, that lateness would add up a datagram at a time (at 14 × 16 a decode token came out 3% slower so). A datagram that leaves later than the core sent it is counted late. The compute's padding (`CpuPad::settle`) sleeps until its work since it resumed ends, pushed back by the high work charged meanwhile, and looks again after it wakes. The node's `core` counts line has what was charged (the kernel's, `core_in_ns` and `core_out_ns`; the protocol's, `core_work_ns`, and its instructions), and its `loop` line its loop thread's CPU. The simulator charges the same way, each input its kind's average ([simulation/](simulation/README.md)).

At 20 × 16 on the study's network a node has four all-reduces a step (five on stage 0, with the PLE layer's; [The all-reduces](#the-all-reduces)). Its partial sum of one is 8 KB a token (2048 floats). In a decode step they go in slices ([protocol.md](protocol.md#slices)): a slice of 512 bytes to each of the 15 other shards of its stage, theirs of its rank back, added, and its slice of the sum to each; each slice is a datagram sent twice (`datagram_copies`), so an all-reduce is 60 datagrams in and 60 out on a node, 4 ms of its core, while the step reads 37–48 MiB of its memory, 80–100 ms. Whole, the 8 KB would go in 8 pieces and their parity to each of the 15, 135 datagrams each way and 59 ms of its link up. The PLE layer's, 544 bytes, goes whole: one datagram, its 32 bytes to add too few to slice. A prompt's chunk's go in slices too (64 KB a partial sum). On a rack's network, with the mixes split, the core's network work at 14 × 16 was about as large as the compute in a decode step. A node of a stage of three layers had 18 all-reduces a step, and in a decode step nine went in slices: it sends a slice of its partial sum to each of the 15 other shards of its stage and takes theirs of its own rank, adds them, sends its slice of the sum to each of the 15 others and takes theirs. A slice is one datagram, with no parity ([Parity](protocol.md#parity)), so with one node a shard such an all-reduce is 30 datagrams in and 30 out on a node. The mixer's input and the six projections down, one datagram each (1040 bytes), go whole: 15 in and 15 out, and a trip less. The measurements that follow are of the earlier network, a switched one on which a value went to its stage once, by multicast, and of the core's fixed costs of then: a node of such a stage took in about 510 datagrams a decode step and sent about 240, which charged its core about 31 and 6 ms, against 57–64 ms of compute. With the projections down in slices too (600 in, 330 out), a decode token took 1.93–1.94 s (2.31–2.37 s when each slice was sent twice), a 128-token prompt's first token 11.7 s (12.1–12.2 s), with the other ops charged by the host's CPU time; by their instructions ([Other ops](#other-ops)), 1.82 s; and with the projections down whole, 1.73 s (p0). An all-reduce in slices takes 2(P − 1) datagrams in and 2(P − 1) out on each node, so the core's share grows with a stage's width.

### Matrix products

A matrix product that reads weights (`MUL_MAT`, `MUL_MAT_ID`) is not charged by its host CPU time. On the host, that time includes waiting for the host's memory, which the device's memory charge already covers, and it grows with whatever else uses the host's memory: with eight nodes started at once on one CCD, the experts' products took 2.2 times as long as alone.

Instead the products are **calibrated** (`MatmulCosts::measure`). For each kind of weights (type, layout, row length, experts or not), the first rows of the largest matrix of that kind, in two sizes both small enough to stay in a core's cache, are multiplied at every number of columns a step can have; the least of 8 runs counts. That gives a cost per byte and a fixed cost per product, at every shape. For experts every shape a step can use is measured (tokens, experts chosen per token, input rows). A product is then charged its weights' bytes times the cost per byte, plus the fixed cost at its shape.

The table is made once per run, before the nodes start, on a core whose other hardware thread is idle (`calibrate`, under half a second at 14 × 16), and every node gets the same table in its plan. A node refuses a plan whose table lacks a kind of its weights or is for shorter steps, and a product that is not in the table stops the node: nothing is guessed. So a product costs the same whenever it runs, whatever else the host is doing.

### Other ops

The other ops (attention, the normalisations, the recurrent layers, gathers, the custom ops) and the work outside graphs are charged by the instructions they retire in user mode, which the kernel counts for the thread (`device::thread_instructions`; the host must let a process count its own, `kernel.perf_event_paranoid` 2 or less, or a node with its CPU emulated stops). An op retires the same instructions however busy the host is: on 14 × 16's shard 16, op by op, 5375 ops with the core's other thread running flat out retired a median of 1.0000 times as many as with it idle, 99% of them within ±0.02%, while their CPU time grew 9% (10–60% by kind).

An instruction's cost differs by op, from 0.04 ns (`MUL`) to 0.6 ns (`ARGSORT`) on this host, and a kind can cost twice as much an instruction in a decode step as in a prompt's chunk (an op's fixed work weighs more on one token). So the table (`OpCosts`) has a cost an instruction for each kind (the ggml op, its sub-op for unary, GLU and custom ops, the types of its result and its first input) at each number of tokens a step can have, 1 to the chunk's length, and one for the work outside graphs. An op is charged its instructions beyond those of running an op alone times its kind's cost at the step's tokens; running an op alone, and an op that does nothing, cost the products' table's fixed cost of it. Fitted on a context of 128 and checked on one of 1024, that came within +1%/−2% of a decode step's CPU on an idle core; one cost a kind, +5%/−6%; a cost an instruction plus a fixed cost an op, 40–70% off.

`calibrate` measures the table after the products', on the steps of the first shard of each stage, loaded as its node loads it: from position 0, steps of 1, 2, … up to the chunk's length tokens in turn, until each has been run and two of the QSA layers' pooled blocks are complete (a step that completes one has ops of its own), and the shard's rows of the head after each one-token step. That is done three times from a cleared state, nothing charged; each kind at each number of tokens takes the least cost an instruction of the three (the first run pays ggml's once-only work and finds the caches cold), a number of tokens a kind was not seen at its nearest one's. At 14 × 16 that takes about 2 seconds and finds 37 kinds, from 0.03 ns an instruction (the PLE convolution) to 0.9 (`FILL`); the work outside graphs, 0.12. A node refuses a plan without the table or for shorter steps, and an op whose kind is not in it stops the node.

With the same tables, shard 16 of 14 × 16 (a 128-token prompt in chunks of 8, then 8 tokens) was charged within 0.02% of the same at every step with its core's other thread running flat out, though its CPU time was 30–40% more; charged by CPU time, it had been charged 3.6–5.8% more (up to 17% for a step). Its chunks of one shape were charged the same to 0.1 ms, where by CPU time they varied by 6%. It was charged 7% less than by CPU time for a chunk and 3% less for a decode step: the CPU time had counted the host's waits for its memory, which the memory charge covers. With all 224 nodes of 14 × 16 on 21 threads, a decode token's compute came to 8% less than by CPU time (0.78 s against 0.85 s; each stage 7.5–9.5% less, the last 4.6%), a prompt's 13–21% less, and the token from 1.93 s to 1.82 s: the more the host is loaded, the more its CPU time had been charged.

### Memory

What an op reads and writes comes from the device's memory at its bandwidth, unless it is still in the core's cache (`cache_kib`, 2 MiB for the compute node: the L3 that resctrl gives a node, one way of its CCD's). The cache model (`DeviceCache` in `device/memory.h`) keeps the address ranges the step's ops touched last, least recently used first out, and starts empty at each step. The same rule applies to every op: a product's weights, its inputs and its result; the rows that `GET_ROWS` reads and `SET_ROWS` writes. Work outside a graph, such as saving a KV cache, is all charged as uncached.

### Storage

The device has one storage and one order for it, whoever asks: the protocol (its checkpoints, a shard's ranges, the table rows it gives) or the compute side (a step's table rows, a shard's load). Every read and write is a request in one queue (`device/storage.h`, `StorageQueue`), which the runtime's device runs on a thread of its own (`device/shared_device.h`) and the simulator's machine as events (`simulator/cluster/machine.h`), so the two cannot order it differently.

- A request has a **tier**, by what waits for it: a step (its table rows, the node's own or those it gives another node's step; a checkpoint the node starts from); another node or a load (a shard's range or a checkpoint read for another node; a shard loaded); nothing soon (a write: a range pulled, a checkpoint, the file of the shards held, a deleted checkpoint, the incarnation). The highest tier goes first, first come, first served within one.
- A request takes the storage a piece at a time, at most the largest request's time, and the order is looked at again between pieces, so a request waits at most a piece for one of a lower tier: a step's rows wait at most one piece of a checkpoint being written, not the whole checkpoint. The largest request is 512 KiB, Linux's SD host driver's (sdhci) cap: about 26 ms at 20 MB/s.
- A piece starts when the storage is free and its request may start, on the device's clock: a compute thread's padding keeps its own device time, which may run ahead of the clock (below), and its read starts there.
- The host's own I/O for a request (a checkpoint's file written or read) runs within its first piece; its time is the device's, not added to it.
- Every access is charged, the small ones too: the shards-held file, a delete, the incarnation each take an access (half a millisecond on the compute node's microSD).
- What the process holds changes at once; what outlives it (a checkpoint, the shards held, a delete, the incarnation) once written: a process that goes first keeps what its storage had.

A step reads its table rows on its own thread: at 14 × 16, stage 0 reads 17 rows per token (one of the token embeddings and 16 of the n-gram table), about 8.7 ms, or about 69 ms for an 8-token chunk.

During a prompt, a node is told the next chunk's tokens (`StepJob::next`) and reads that chunk's rows while it computes the current one (`CpuPad::storage_ahead`). So only the first chunk waits for its rows. At 20 × 16, stage 0's chunk step went from 193–210 ms to 102–115 ms with this read-ahead and the convolution op. A decode step's token is not known in advance, so its rows cannot be read ahead.

### Time

The node computes at the host's full speed and keeps a running total of when the work it has done would finish on the device. Each op takes as long as its slower resource, compute or memory, as a real core overlaps the two (`CpuPad::roofline`), plus a small fixed cost per op. Before a partial sum goes out and at the end of a step, the node sleeps until the device would be done, its compute pushed back by the core's network work meanwhile (above). Meanwhile a low-priority "burner" keeps the core busy so that it does not clock down ([emulator.md](emulator.md#cpu)). If the node wakes up later than it should, the delay is counted as **late** (`late_ns`, in the node's `steps:` log line).

On 7 threads of one CCD, 240 nodes decoding were late 0.12% of their computing time. A full pipeline of a 256-token prompt, with every stage busy at once, was late 21%: the threads and the CCD's memory were overloaded.

### Why charge and sleep

A node could instead spin through its padding and let resctrl cap its memory bandwidth at the device's. Measured op by op on a 2 × 2 node (`pad-bench --ops --meter`), that does not behave like the device: under the cap, an op's waits on memory show up as CPU time and get charged again as compute (5 to 90 times too much for some ops), while resctrl lets bursts through the cap. A prompt step took about twice the charged time. A spinning node also keeps its thread busy, so every node would need a thread of its own.

### The host underneath

The device's time takes nothing of the host's CPU time: the products by their table, the rest by their instructions and the other table, both measured once per run on a core whose other hardware thread is idle. (When the CPU charge was a multiple of the host's CPU time, with sixteen nodes on one CCD's eight cores, both hardware threads busy and each node calibrating its own products' table, a prompt step was charged 23–25% more than alone; with eight nodes, one per core, there was no change.) A busy host now only makes a node late: its work takes the host longer than the device's time allows, and its steps end later than due (`late_ns`, above), which the run reports. So both hardware threads of a core may hold nodes. Timed runs still lock the cores to one clock (`emulator/freq_lock.sh`, [emulator.md](emulator.md#cpu), [experiments.md](experiments.md)), and a run flags node threads whose core's other thread, free of nodes, was busy more than 10% of the time.
