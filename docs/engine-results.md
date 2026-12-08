# Engine results: a pipeline with direct hops

swarm's own engine (`engine/`) runs Qwen4-35B-A3B Q4_K_M as a pipeline of emulated nodes, each holding a contiguous range of layers and passing the hyper-connection residual (32 KB per token) straight to the next node; the last node samples and sends the token back to node 0. Same emulated nodes as the [baseline](baseline-results.md): one hardware thread each, memory bandwidth capped at 10 GB/s ÷ 4 with 2 MB of L3, one switch with 1 Gbit and 0.2 ms links, time dilation 4. Rates are emulated tokens per second. 2026-12-07; raw output under `runs/engine/`.

## Correctness

The engine follows llama.cpp's graph for this model on the same ggml (`dd3417b`): the fused hyper-connection ops, the routed experts in `CPU_REPACK`, QSA with its indexer (see Long context below), prompts in pieces of 512 tokens as llama.cpp's ubatch. `engine/check.py` compares with llama.cpp's tensors and greedy tokens: every saved tensor of the prefill and the first decode steps is identical, with the weights mapped, loaded as a node loads them, and layer by layer. Split over 2 processes, 8 and 15 emulated nodes, all 64 greedy tokens are identical too.

## One request

Layers are split so that the largest per-token read is as small as possible (`engine/plan.py`). Each layer reads 61-87 MiB per token, the output head 523 MiB, so the last node gets only layer 39 and the head (585 MiB); with 8 nodes the others read 323-380 MiB.

| configuration | decode, 3 runs | mean |
|---|---|---|
| engine, 8 nodes | 2.65, 2.58, 2.60 | 2.61 |
| engine, 15 nodes | 2.58, 2.56, 2.58 | 2.57 |
| llama.cpp RPC, 8 nodes | | 2.43 |
| llama.cpp RPC, 15 nodes | | 2.30 |
| 1 node with the whole model | | 2.80 |

Where a token's time goes (`engine/analyze.py`, from each node's trace on the shared clock):

| | total | compute | network | graph build | other |
|---|---|---|---|---|---|
| 8 nodes | 377 ms | 365 ms | 11.5 ms (8 hops of 1.44) | 0.4 ms | 0.6 ms |
| 15 nodes | 388 ms | 364 ms | 22.7 ms (15 hops of 1.51) | 0.4 ms | 0.8 ms |

- Compute adds up to what one node takes for the whole model (llama.cpp: 357 ms per token): splitting costs nothing in compute, and a single request is never faster than one big node, since the layers run one after another.
- The network costs one hop per node per token, 3% of the time with 8 nodes and 6% with 15. llama.cpp's relay through node 0 cost 5% and 10%.
- A hop takes about twice what the links alone would (0.4 ms of delay plus about 0.3 ms to send 32 KB at 1 Gbit). TCP's congestion window stays small for this traffic (one 32 KB burst per token), and Linux paces a flow at about twice its window per round trip, so the burst goes out slower than the link allows. Raising the initial congestion and receive window to 64 segments on every node's route (the emulator's `network.initcwnd`, `run.py --initcwnd 64`; `runs/engine/emu8-bytes-cwnd64-20261207-141407/`) cuts a hop to 0.92 ms and the network to 7.4 ms per token (decode 2.65); turning off the slow start after idle (`tcp_slow_start_after_idle=0` in every node) changes nothing (1.46 ms per hop). The runs above keep Linux's defaults, as a deployment would.
- Rebuilding the graph every step costs 0.05 ms per node: not worth caching.
- The last node computes 60 ms per token, the others 39-48 ms (8 nodes): with several requests in flight it sets the limit.

## Several requests

Requests in flight fill the pipeline: while one sequence's step is on node 3, another's is on node 5. Each node still computes one sequence at a time (no batching). 2S requests of 32 tokens at concurrency S; every request's tokens equal llama.cpp's.

![engine throughput](figures/engine_throughput.svg)

| concurrency | 8 nodes | 15 nodes |
|---|---|---|
| 1 | 2.55 | 2.57 |
| 2 | 4.97 | |
| 4 | 9.96 | 9.73 |
| 8 | 15.24 | 15.84 |
| 15-16 | 15.63 | 16.21 |

Total tokens per second (emulated), from the first request sent to the last token received.

- Up to 4 requests the throughput grows almost in proportion; then it stops near 16 tokens per second, the rate of the slowest node: the last one computes the output head (523 MiB per token) and layer 39 in 60 ms, a limit of 16.6.
- 15 nodes do not raise the limit: the last node holds the same layer and head. Splitting the output head lifts it (next section).
- llama.cpp RPC cannot do this: every step of every sequence goes through node 0, which also drives the computation.

## Splitting the output head

The output head can go to nodes of its own, split by rows (token ids). The last node with layers sends the last position's state (32 KB) to each of them; each sends its best token and that token's logit to node 0, which takes the best one: the same token as greedy sampling over all logits, so every token still equals llama.cpp's. `engine/plan.py` picks the number of head nodes that makes the slowest node fastest: 1 of 8 nodes, 2 of 15. Bounds from the [performance model](performance-model.md).

| | 8 nodes | 15 nodes |
|---|---|---|
| one request | 2.66 | 2.71 |
| requests in flight | 16.68 (8), 17.14 (16) | 29.22 (15) |
| head on the last node | 15.24 (8), 15.63 (16) | 16.21 (15) |
| bound | 18.9 | 32.3 |

- 15 nodes reach 1.8 times the throughput with the head on the last node. The slowest node is now node 12 (layers 36-39, 31.7 ms per token); the two head nodes take 28 ms each.
- With 8 nodes the head node is still the slowest (53.5 ms per token). The gain, 10%, is not established yet: each figure is one run, and under load the 8 nodes computed 2-7% slower than alone.
- That slowdown comes from placement: the emulator put the 8 nodes on both threads of 4 cores, so two nodes busy at once share a core. With 16 requests in flight they computed 1-4% slower than alone; placed on one thread of 8 cores (`run.py --placement spread`), not at all, though other users kept up to 25% of the cores' other threads busy (`runs/engine/emu8-bytes-h1-20261207-154658`, `-154839`, `emu8-bytes-h1-spread-20261207-154342`, `-154422`). 15 nodes on both threads of their cores showed no slowdown either; why is not known.
- A single request gets faster too: two head nodes compute their halves at once, 368 ms per token against 388 on 15 nodes.
- The runs reach 90-91% of the bound: with the slowest node's time under load in place of the model's, 93-95%; the rest is requests queueing behind the slowest node.

## Long context

QSA, the model's attention in 10 of its 40 layers, keeps 2048 positions per token: an indexer (4 heads of 128) scores every block of 4 positions with a pooled key, the 512 best blocks and the token's incomplete block stay visible, a mask hides the rest. The engine computes it as llama.cpp does: the raw and pooled indexer keys cached in f16, `ggml_lightning_indexer`, `ggml_top_k`, `ggml_top_k_mask`, and the cache padded to 256 positions.

- Correct: three of llama.cpp's own documents as prompts, 1879, 7352 and 13149 tokens (`engine/check.py --long`; the references use one thread, as a node does, because from 512 positions on a decode step splits the cache over the threads). In one process every saved tensor of the first decode steps and all 64 greedy tokens are identical; over 2 processes (16 tokens) and 15 emulated nodes (32 tokens, `run.py --nodes 15 --prompts long --check`) all greedy tokens are identical.
- One request on 15 nodes with 2 head nodes (`runs/engine/emu15-bytes-h2-long-20261207-171251`; 64K: the first long prompt repeated, `run.py --context 65536`, `emu15-bytes-h2-ctx65536-20261207-174921`), against the same layout at short context (`emu15-bytes-h2-20261207-145903`, 368 ms per token):

| context | ms per token | decode | model |
|---|---|---|---|
| short | 368 | 2.71 | |
| 1.9K | 398 | 2.51 | 404 |
| 7.4K | 402 | 2.49 | 408 |
| 13K | 412 | 2.42 | 408 |
| 64K | 440 | 2.27 | 414 |

- Only the 10 nodes holding a QSA layer slow down, by 3.2 ms per token at 1.9K, 4.4 ms at 13K and 7.2 ms at 64K; the other nodes and the hops do not change. In one process on one thread, attention takes 12.2 ms per token at 1.9K against 0.2 ms at short context; the indexer's ops together take 0.5 ms.
- ggml's CPU attention scans the cache once per query head. QSA has 16 query heads and 2 KV heads, so each KV head's keys and values are read 8 times: 31 MB per layer at 1.9K. A node has 2 MB of L3, so it reads them from memory: 3.1 ms at its bandwidth. One process with the host's 32 MB of L3 reads them from cache. The mask caps it: attention skips the hidden positions, so from 2K on a layer reads at most 2051 positions per query head (34 MB), and the rest grows slowly (the mask, the pooled keys). The [performance model](performance-model.md#long-context) adds these bytes: within 1.5% of the runs up to 13K, 6% under at 64K, where 2.6 ms per QSA layer go beyond the bytes it counts (it leaves out the compute that grows with the context: scanning 64K mask entries per query head, scoring 16K pooled keys).
- Reading each KV head once for its 8 query heads would keep every head's sums in the same order and save most of this; it means changing ggml's CPU attention, and is left for later.
- The first token is not measured: the emulator slows bandwidth, not compute, and a long prompt's prefill is compute bound.

## Split layers

Below one layer per node (0.47 GiB) a pipeline has no smaller node, and a pipeline is never faster than one node with all the weights. Splitting layers answers both: a group of P nodes holds a range of layers, each node a share of every layer of it, and the P nodes compute each token's step together; groups pass the hidden state along as pipeline nodes do (`run.py --split-layers P`).

- A node holds the Gated DeltaNet's key heads 16/P and the value heads that use them, QSA's query heads 16/P with the one KV head they share (its K, V and cache), 256/P routed experts and 1/P of the shared expert's inner rows; the hyper-connection mixing, the router, the norms, the indexer and the PLE layer every node holds and computes whole (630 MiB per token in all). The last group's nodes hold the output head by rows.
- Two syncs per layer, after the mixer and after the experts: every node sends its partial sum (8 KB per token) to the others and adds all P in rank order, so every node of a group ends a step with the same hidden state, bit for bit.
- A layer runs as three graphs cut at the syncs; the router's experts come back to the host, which keeps the node's own. 121 graphs per token with one group of 8: 0.8 ms of graph building per node.

### Correctness

- Split over 1 node, the same graphs give llama.cpp's numbers bit for bit (every saved logit, all 64 tokens).
- Split over 2, 4 and 8 nodes the sums are added in another order. Every layer alone on llama.cpp's input (`swarm-node --layerwise <ref> --split P`): median error 1e-7 for both kinds of layer, the worst layers 5e-4 to 1.2e-3. Those are single tokens whose input to a quantized product sits on a rounding boundary of its 8-bit blocks: the same experts, in the same order, with the same weights as llama.cpp's, and the same error for every P.
- The model amplifies such rounding: unsplit, a 1e-5 change of layer 1's input moves the last layer by 7% and the logits as much as splitting does (9-15%). Fed llama.cpp's tokens, 57-59 of 64 greedy tokens are llama.cpp's; generating freely, the tokens part at the first near tie (llama.cpp's top two are 0.03 apart at step 1). Distributed, every run gives the tokens of the same split in one process bit for bit (`run.py --check`). With the 7352-token prompt split over 8 nodes in one process (one thread each), 61 of 64 tokens are llama.cpp's when fed its tokens: QSA works with a node's own query heads and one KV head.
- Node 0 alone orders group 0's steps: the last group's nodes send their best token to node 0, which hands the rest of group 0 each request and each next token over one connection per node; with several requests in flight, nodes deciding on their own could start different steps and wait for each other's partial sums forever. 4 requests, 2 at a time, on 2 groups of 2 processes and on 2 groups of 8 emulated nodes: every token the split's in one process (`emu16-bytes-s8-spread-20261207-231252`).
- Found on the way: ggml's repacked expert product (CPU_REPACK `mul_mat_id`) computes wrong results when a token lists the same expert twice, which llama.cpp never does; a node pads a token's experts with ones it does not use.

### One request

One request on the emulated nodes (`spread` placement: the nodes of a group compute at once); a node's memory: weights and the cache of 2048 tokens. resctrl's cap does not hold for a node that reads in bursts of a few milliseconds ([stage0-results.md](stage0-results.md#bursts)), and nodes of split layers do: measured with resctrl's monitoring counters they read at 11.5-15.5 GB/s while computing, pipeline nodes at 10.0. The last columns scale each node's compute to the cap.

| nodes | layout | per node | measured | bandwidth | at the cap | of one node | model |
|---|---|---|---|---|---|---|---|
| 8 | pipeline | 2.84 GiB | 2.56 tok/s | 10.0 GB/s | 2.56 | 93% (97% before) | 97% |
| 8 | 1 group of 8 | 3.02 GiB | 6.09 | 15.9 | 4.87 | 178% | 178% |
| 8 | 2 groups of 4 | 2.88 GiB | 5.33 | 13.1 | 4.50 | 164% | 165% |
| 12 | 3 groups of 4 | 1.95 GiB | 5.35 | 13.2 | 4.50 | 164% | 164% |
| 14 | 7 groups of 2 | 1.71 GiB | 3.89 | 11.5 | 3.52 | 128% | 127% |
| 16 | 2 groups of 8 | 1.55 GiB | 5.88 | 15.5 | 4.76 | 174% | 176% |
| 24 | 3 groups of 8 | 1.04 GiB | 5.86 | 15.6 | 4.74 | 173% | 175% |

`runs/engine/emu8-bytes-h1-20261207-184056`, `emu8-bytes-s8-spread-20261207-224809` (repeats: 4.76 at the cap, `-184201`; 4.80 with node 0 ordering group 0's steps, `-231111`), `emu8-bytes-s4-spread-20261207-184356`, `emu12-bytes-s4-spread-20261207-184508`, `emu14-bytes-s2-spread-20261207-184544`, `emu16-bytes-s8-spread-20261207-225049`, `emu24-bytes-s8-spread-20261207-225142`. 16 and 24 nodes run on CCD 0 and 1 (`run.py --cpus`; 24 nodes with a 2.5 GiB memory limit each, `--node-mem`, to fit the container: they need 1.04). The pipeline run had other users on 16% of its CPUs' time (2.66 tok/s measured before).

- With the same 8 nodes, splitting every layer over all of them makes one request 1.8 times as fast as the pipeline: 174-178% of one node with all the weights, where a pipeline stays below 100%.
- More groups of 8 keep that speed with smaller nodes: 174% with 16 nodes of 1.55 GiB, 173% with 24 nodes of 1.04 GiB. The bytes per token stay the same, spread over more groups; each group adds a hop between groups (1.5 ms per token).
- Where a token's time goes with one group of 8 (emulated, at the measured bandwidth; `emu8-bytes-s8-spread-20261207-224809`): 70 ms computing, 92 ms waiting for the others' partial sums, 0.7 ms building graphs, per node. From the traces, a sync takes 1.15 ms: 0.79 ms of network (from the last node being ready to its part read: sending 7 parts of 8 KB one after another, 0.4 ms of link delay; the links alone take 0.86 ms) and 0.36 ms waiting for the slowest node (the one with the most of a token's 8 experts, 2.56 on average with 8 nodes against 1 if they were even, and jitter). 80 syncs: 63 ms of network, 28 ms of waiting per token.
- Groups of 2 pay the experts most: the busier node of two holds 5.1 of a token's 8 experts on average.
- The [performance model](performance-model.md#how-small-a-node-can-be) with the replicated parts, one KV head per node, the busiest node's experts and one-way syncs predicts all six within 2% at the cap, counting the links alone: an 8 KB partial sum fits TCP's initial window, and the emulated nodes' software costs are small (see the model's limits).

## Nodes with a Raspberry Pi 5's CPU

The runs above have the emulated nodes compute at the host's speed: dilation slows memory bandwidth, not the CPU, so in emulated time a node had four host threads' worth of CPU, several times a Raspberry Pi 5's. Memory-bound products are unaffected (the bandwidth cap stands for the Pi's), but graph ops on small tensors, graph building, the host's work and every message's system calls ran too fast, and split layers do these 80 times per token. `run.py --device pi5` (the default for emulated nodes since 12-08) pads them to a Pi 5's speed:

- How much slower: from published benchmarks, as no Pi 5 was at hand. Geekbench 6 single-core: Pi 5 770 (the Raspberry Pi blog, over a hundred runs), the host's Threadripper PRO 9975WX about 3350, so 4.35 for single-threaded work; multi-core: Pi 5 1600, so 2.1 for graph ops on the Pi's 4 cores against one host thread. Arm measured 13.8 GB/s of sustained reads on a Pi 5 (11.8 for decoding): the nodes' 10 GB/s stays.
- How: work taking t of a thread's CPU on the host has to take ratio x 4 x t of wall clock (dilation 4), so a node waits (ratio x 4 - 1) x t more. Graphs run op by op (the same numbers, bit for bit); after each op other than a product reading weights the node spins for the padding, after taking off the time the op's data takes from memory when it does not fit a core's cache (512 KB, a Pi 5's L2: a DeltaNet state on a node with all its heads). The rest of the main thread's CPU is padded before each graph and before each message out; sending and receiving threads sleep for theirs (on a Pi 5 they run on other cores). Not slowed: the kernel's network work on other CPUs, thread wake-ups.
- Memory-bound time: products reading weights and ops on data beyond the cache, measured per step; resctrl's cap lets the bursts between padded ops through, so the bandwidth over that time (11.6-19 GB/s) is scaled to the cap, in pipelines too.

One request, 32 tokens, at the bandwidth cap (`runs/engine/*-pi5-20261208-*`); one node with all the weights from the model fitted on the 8-node pipeline: 460 ms per token, 2.18 tokens per second (2.74 with the host's CPU).

| nodes | layout | largest node | tok/s | of one node | before (host CPU) |
|---|---|---|---|---|---|
| 8 | pipeline | 2.8 GiB | 2.11 | 97% | 97% |
| 15 | pipeline, 2 head nodes | 1.9 GiB | 2.19 | 101% | 99% |
| 14 | 7 groups of 2 | 1.7 GiB | 2.73 | 126% | 128% |
| 12 | 3 groups of 4 | 1.95 GiB | 3.48 | 160% | 164% |
| 8 | 1 group of 8 | 3.0 GiB | 3.49 | 160% | 174-178% |
| 16 | 2 groups of 8 | 1.55 GiB | 3.60 | 166% | 174% |
| 24 | 3 groups of 8 | 1.04 GiB | 3.58 | 165% | 173% |

- Every run gives the tokens of llama.cpp (pipelines) or of the same split in one process, bit for bit.
- Everything is slower, one node with all the weights too (21%): the pipeline stays at one node's speed, split layers lose 2-14 points (one group of 8 the most), as they pay CPU on every node for the parts held whole and build three graphs per layer.
- The Pi 5's ratios at their ends (2, 3.5 and 4.35, 5) move one group of 8 from 3.68 to 3.31 tokens per second, and one node with all the weights about as much.
- Where a token's 287 ms go with one group of 8, per node: 116 ms of memory-bound reads (at the cap), 106 ms of syncs, 80 of 1.33 ms (0.82 ms of network, 0.50 ms waiting for the slowest node: its extra experts and the jitter of 8 nodes' CPU), 43 ms of graph building and the host's work (121 graphs, about 0.36 ms each on a Pi 5), 20 ms of graph ops. A pipeline node of 5 layers: about 48 ms of memory-bound reads at the cap and 9 ms of CPU padding.
- The next round's targets follow: the syncs (their network and their waiting), then rebuilding 121 graphs per token (cache and reuse them), then the graph ops.

### A Raspberry Pi 4

`run.py --device pi4`: memory bandwidth 4 GB/s (STREAM 3.4-3.8 GB/s and RAMspeed 4.2-4.4 GB/s on OpenBenchmarking; a 1.2 GB model decodes 2.5 times slower than on a Pi 5), CPU 2.2 times slower than a Pi 5 on its 4 cores and 2.4 times on one (the Raspberry Pi blog). One node with all the weights: 1207 ms per token, 0.83 tokens per second.

| nodes | layout | tok/s | of one node | Pi 5 |
|---|---|---|---|---|
| 8 | pipeline | 0.82 | 99% | 97% |
| 15 | pipeline, 2 head nodes | 0.88 | 106% | 101% |
| 14 | 7 groups of 2 | 1.10 | 132% | 126% |
| 12 | 3 groups of 4 | 1.42 | 171% | 160% |
| 8 | 1 group of 8 | 1.51 | 183% | 160% |
| 16 | 2 groups of 8 | 1.56 | 188% | 166% |
| 24 | 3 groups of 8 | 1.55 | 188% | 165% |

`runs/engine/*-pi4-20261208-*`, every token llama.cpp's or the same split's in one process, bit for bit.

- Splitting gains more on the slower device: its reads and CPU work take about 2.5 times as long while a sync's network costs the same (0.83 ms), so with one group of 8 the syncs are 25% of a token against 37% on a Pi 5. Waiting for the slowest node grows with the slower CPU (1.1-1.2 ms per sync at P = 8, against 0.5).
