# Speed results

How fast OldNet runs the model over the nodes ([compute.md](../compute.md)): pipelines, the output head on nodes of its own, long context, split layers, nodes with a Raspberry Pi's CPU. Same emulated nodes as the [baseline](baseline.md): one hardware thread each, memory bandwidth capped at 10 GB/s ÷ 4 with 2 MB of L3, one switch with 1 Gbit and 0.2 ms links, time dilation 4. Rates are emulated tokens per second. 2026-12-07 and 08; raw output under `runs/engine/`.

## Correctness

`src/experiments/model_check.py` against llama.cpp: every saved tensor of the prefill and the first decode steps is identical, with the weights mapped, loaded as a node loads them, and layer by layer. Split over 2 processes, 8 and 15 emulated nodes, all 64 greedy tokens are identical too.

## One request

Each layer reads 61-87 MiB per token, the output head 523 MiB, so the last node gets only layer 39 and the head (585 MiB); with 8 nodes the others read 323-380 MiB.

| configuration | decode, 3 runs | mean |
|---|---|---|
| OldNet, 8 nodes | 2.65, 2.58, 2.60 | 2.61 |
| OldNet, 15 nodes | 2.58, 2.56, 2.58 | 2.57 |
| llama.cpp RPC, 8 nodes | | 2.43 |
| llama.cpp RPC, 15 nodes | | 2.30 |
| 1 node with the whole model | | 2.80 |

Where a token's time goes (`src/analysis/analyze.py`, from each node's trace on the shared clock):

| | total | compute | network | graph build | other |
|---|---|---|---|---|---|
| 8 nodes | 377 ms | 365 ms | 11.5 ms (8 hops of 1.44) | 0.4 ms | 0.6 ms |
| 15 nodes | 388 ms | 364 ms | 22.7 ms (15 hops of 1.51) | 0.4 ms | 0.8 ms |

- Compute adds up to what one node takes for the whole model (llama.cpp: 357 ms per token): splitting costs nothing in compute, and a single request is never faster than one big node, since the layers run one after another.
- The network costs one hop per node per token, 3% of the time with 8 nodes and 6% with 15. llama.cpp's relay through node 0 cost 5% and 10%.
- A hop takes about twice what the links alone would (0.4 ms of delay plus about 0.3 ms to send 32 KB at 1 Gbit). TCP's congestion window stays small for this traffic (one 32 KB burst per token), and Linux paces a flow at about twice its window per round trip, so the burst goes out slower than the link allows. Raising the initial congestion and receive window to 64 segments on every node's route (the emulator's `network.initcwnd`; `runs/engine/emu8-bytes-cwnd64-20261207-141407/`) cuts a hop to 0.92 ms and the network to 7.4 ms per token (decode 2.65); turning off the slow start after idle (`tcp_slow_start_after_idle=0` in every node) changes nothing (1.46 ms per hop). The runs above keep Linux's defaults, as a deployment would.
- Rebuilding the graph every step costs 0.05 ms per node: not worth caching.
- The last node computes 60 ms per token, the others 39-48 ms (8 nodes): with several requests in flight it sets the limit.

## Several requests

2S requests of 32 tokens at concurrency S; every request's tokens equal llama.cpp's.

![throughput](../figures/engine_throughput.svg)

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

The layout with the slowest node fastest has 1 of 8 nodes, 2 of 15 holding rows of the head; every token still equals llama.cpp's. Bounds from the [performance model](performance-model.md).

| | 8 nodes | 15 nodes |
|---|---|---|
| one request | 2.66 | 2.71 |
| requests in flight | 16.68 (8), 17.14 (16) | 29.22 (15) |
| head on the last node | 15.24 (8), 15.63 (16) | 16.21 (15) |
| bound | 18.9 | 32.3 |

- 15 nodes reach 1.8 times the throughput with the head on the last node. The slowest node is now node 12 (layers 36-39, 31.7 ms per token); the two head nodes take 28 ms each.
- With 8 nodes the head node is still the slowest (53.5 ms per token). The gain, 10%, is not established yet: each figure is one run, and under load the 8 nodes computed 2-7% slower than alone.
- That slowdown comes from placement: the emulator put the 8 nodes on both threads of 4 cores, so two nodes busy at once share a core. With 16 requests in flight they computed 1-4% slower than alone; placed on one thread of 8 cores (placement `spread`), not at all, though other users kept up to 25% of the cores' other threads busy (`runs/engine/emu8-bytes-h1-20261207-154658`, `-154839`, `emu8-bytes-h1-spread-20261207-154342`, `-154422`). 15 nodes on both threads of their cores showed no slowdown either; why is not known.
- A single request gets faster too: two head nodes compute their halves at once, 368 ms per token against 388 on 15 nodes.
- The runs reach 90-91% of the bound: with the slowest node's time under load in place of the model's, 93-95%; the rest is requests queueing behind the slowest node.

## Long context

- Correct: three of llama.cpp's own documents as prompts, 1879, 7352 and 13149 tokens (`src/experiments/model_check.py --long`; the references use one thread, as a node does, because from 512 positions on a decode step splits the cache over the threads). In one process every saved tensor of the first decode steps and all 64 greedy tokens are identical; over 2 processes (16 tokens) and 15 emulated nodes (32 tokens, the long prompts, checked against one process) all greedy tokens are identical.
- One request on 15 nodes with 2 head nodes (`runs/engine/emu15-bytes-h2-long-20261207-171251`; 64K: the first long prompt repeated, a context of 65536, `emu15-bytes-h2-ctx65536-20261207-174921`), against the same layout at short context (`emu15-bytes-h2-20261207-145903`, 368 ms per token):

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

A stage of P nodes shares every layer of its range ([compute.md](../compute.md#split-layers)).

### Correctness

- Split over 1 node, the same graphs give llama.cpp's numbers bit for bit (every saved logit, all 64 tokens).
- Split over 2, 4 and 8 nodes the sums are added in another order. Every layer alone on llama.cpp's input (`model-check --layerwise <ref> --split P`): median error 1e-7 for both kinds of layer, the worst layers 5e-4 to 1.2e-3. Those are single tokens whose input to a quantized product sits on a rounding boundary of its 8-bit blocks: the same experts, in the same order, with the same weights as llama.cpp's, and the same error for every P.
- The model amplifies such rounding: unsplit, a 1e-5 change of layer 1's input moves the last layer by 7% and the logits as much as splitting does (9-15%). Fed llama.cpp's tokens, 57-59 of 64 greedy tokens are llama.cpp's; generating freely, the tokens part at the first near tie (llama.cpp's top two are 0.03 apart at step 1). Distributed, every run gives the tokens of the same split in one process bit for bit. With the 7352-token prompt split over 8 nodes in one process (one thread each), 61 of 64 tokens are llama.cpp's when fed its tokens: QSA works with a node's own query heads and one KV head.
- Several requests in flight, node 0 ordering stage 0's steps: 4 requests, 2 at a time, on 2 stages of 2 processes and on 2 stages of 8 emulated nodes: every token the split's in one process (`emu16-bytes-s8-spread-20261207-231252`).

### One request

One request on the emulated nodes (`spread` placement: the nodes of a stage compute at once); a node's memory: weights and the cache of 2048 tokens. resctrl's cap does not hold for a node that reads in bursts of a few milliseconds ([emulator-checks.md](emulator-checks.md#bursts-burst)), and nodes of split layers do: measured with resctrl's monitoring counters they read at 11.5-15.5 GB/s while computing, pipeline nodes at 10.0. The last columns scale each node's compute to the cap.

| nodes | layout | per node | measured | bandwidth | at the cap | of one node | model |
|---|---|---|---|---|---|---|---|
| 8 | pipeline | 2.84 GiB | 2.56 tok/s | 10.0 GB/s | 2.56 | 93% (97% before) | 97% |
| 8 | 1 stage of 8 | 3.02 GiB | 6.09 | 15.9 | 4.87 | 178% | 178% |
| 8 | 2 stages of 4 | 2.88 GiB | 5.33 | 13.1 | 4.50 | 164% | 165% |
| 12 | 3 stages of 4 | 1.95 GiB | 5.35 | 13.2 | 4.50 | 164% | 164% |
| 14 | 7 stages of 2 | 1.71 GiB | 3.89 | 11.5 | 3.52 | 128% | 127% |
| 16 | 2 stages of 8 | 1.55 GiB | 5.88 | 15.5 | 4.76 | 174% | 176% |
| 24 | 3 stages of 8 | 1.04 GiB | 5.86 | 15.6 | 4.74 | 173% | 175% |

`runs/engine/emu8-bytes-h1-20261207-184056`, `emu8-bytes-s8-spread-20261207-224809` (repeats: 4.76 at the cap, `-184201`; 4.80 with node 0 ordering stage 0's steps, `-231111`), `emu8-bytes-s4-spread-20261207-184356`, `emu12-bytes-s4-spread-20261207-184508`, `emu14-bytes-s2-spread-20261207-184544`, `emu16-bytes-s8-spread-20261207-225049`, `emu24-bytes-s8-spread-20261207-225142`. 16 and 24 nodes run on CCD 0 and 1 (24 nodes with a 2.5 GiB memory limit each, to fit the container: they need 1.04). The pipeline run had other users on 16% of its CPUs' time (2.66 tok/s measured before).

- With the same 8 nodes, splitting every layer over all of them makes one request 1.8 times as fast as the pipeline: 174-178% of one node with all the weights, where a pipeline stays below 100%.
- More stages of 8 keep that speed with smaller nodes: 174% with 16 nodes of 1.55 GiB, 173% with 24 nodes of 1.04 GiB. The bytes per token stay the same, spread over more stages; each stage adds a hop between stages (1.5 ms per token).
- Where a token's time goes with one stage of 8 (emulated, at the measured bandwidth; `emu8-bytes-s8-spread-20261207-224809`): 70 ms computing, 92 ms waiting for the others' partial sums, 0.7 ms building graphs, per node. From the traces, an all-reduce takes 1.15 ms: 0.79 ms of network (from the last node being ready to its part read: sending 7 parts of 8 KB one after another, 0.4 ms of link delay; the links alone take 0.86 ms) and 0.36 ms waiting for the slowest node (the one with the most of a token's 8 experts, 2.56 on average with 8 nodes against 1 if they were even, and jitter). 80 all-reduces: 63 ms of network, 28 ms of waiting per token.
- Stages of 2 pay the experts most: the busier node of two holds 5.1 of a token's 8 experts on average.
- The [performance model](performance-model.md#how-small-a-node-can-be) with the replicated parts, one KV head per node, the busiest node's experts and one-way all-reduces predicts all six within 2% at the cap, counting the links alone: an 8 KB partial sum fits TCP's initial window, and the emulated nodes' software costs are small (see the model's limits).

## Nodes with a Raspberry Pi 5's CPU

The runs above have the emulated nodes compute at the host's speed, several times a Raspberry Pi 5's; split layers pay for that the most, as they do graph ops on small tensors, build graphs and send messages 80 times per token. Nodes equivalent to a Raspberry Pi 5 (`src/emulator/devices.py`, pi5; the first phase's default from 12-08) pad their CPU work to a Pi 5's speed ([compute.md](../compute.md#nodes-as-devices)). The memory-bound time is scaled to the cap, in pipelines too: the bursts between padded ops read at 11.6-19 GB/s.

One request, 32 tokens, at the bandwidth cap (`runs/engine/*-pi5-20261208-*`); one node with all the weights from the model fitted on the 8-node pipeline: 460 ms per token, 2.18 tokens per second (2.74 with the host's CPU).

| nodes | layout | largest node | tok/s | of one node | before (host CPU) |
|---|---|---|---|---|---|
| 8 | pipeline | 2.8 GiB | 2.11 | 97% | 97% |
| 15 | pipeline, 2 head nodes | 1.9 GiB | 2.19 | 101% | 99% |
| 14 | 7 stages of 2 | 1.7 GiB | 2.73 | 126% | 128% |
| 12 | 3 stages of 4 | 1.95 GiB | 3.48 | 160% | 164% |
| 8 | 1 stage of 8 | 3.0 GiB | 3.49 | 160% | 174-178% |
| 16 | 2 stages of 8 | 1.55 GiB | 3.60 | 166% | 174% |
| 24 | 3 stages of 8 | 1.04 GiB | 3.58 | 165% | 173% |

- Every run gives the tokens of llama.cpp (pipelines) or of the same split in one process, bit for bit.
- Everything is slower, one node with all the weights too (21%): the pipeline stays at one node's speed, split layers lose 2-14 points (one stage of 8 the most), as they pay CPU on every node for the parts held whole and build three graphs per layer.
- The Pi 5's ratios at their ends (2, 3.5 and 4.35, 5) move one stage of 8 from 3.68 to 3.31 tokens per second, and one node with all the weights about as much.
- Where a token's 287 ms go with one stage of 8, per node: 116 ms of memory-bound reads (at the cap), 106 ms of all-reduces, 80 of 1.33 ms (0.82 ms of network, 0.50 ms waiting for the slowest node: its extra experts and the jitter of 8 nodes' CPU), 43 ms of graph building and the host's work (121 graphs, about 0.36 ms each on a Pi 5), 20 ms of graph ops. A pipeline node of 5 layers: about 48 ms of memory-bound reads at the cap and 9 ms of CPU padding.
- The next round's targets follow: the all-reduces (their network and their waiting), then rebuilding 121 graphs per token (cache and reuse them), then the graph ops.

### A Raspberry Pi 4

Nodes equivalent to a Raspberry Pi 4 (`src/emulator/devices.py`, pi4): memory bandwidth 4 GB/s, CPU 2.2 times slower than a Pi 5 on its 4 cores and 2.4 times on one ([compute.md](../compute.md#nodes-as-devices)). One node with all the weights: 1207 ms per token, 0.83 tokens per second.

| nodes | layout | tok/s | of one node | Pi 5 |
|---|---|---|---|---|
| 8 | pipeline | 0.82 | 99% | 97% |
| 15 | pipeline, 2 head nodes | 0.88 | 106% | 101% |
| 14 | 7 stages of 2 | 1.10 | 132% | 126% |
| 12 | 3 stages of 4 | 1.42 | 171% | 160% |
| 8 | 1 stage of 8 | 1.51 | 183% | 160% |
| 16 | 2 stages of 8 | 1.56 | 188% | 166% |
| 24 | 3 stages of 8 | 1.55 | 188% | 165% |

`runs/engine/*-pi4-20261208-*`, every token llama.cpp's or the same split's in one process, bit for bit.

- Splitting gains more on the slower device: its reads and CPU work take about 2.5 times as long while an all-reduce's network costs the same (0.83 ms), so with one stage of 8 the all-reduces are 25% of a token against 37% on a Pi 5. Waiting for the slowest node grows with the slower CPU (1.1-1.2 ms per all-reduce at P = 8, against 0.5).

## Partial sums by multicast

With one stage of 8 Raspberry Pi 5 nodes an all-reduce took 0.82 ms of network: from the last node being ready to the last partial sum in, 852 µs at the median. That is the links' bound: 0.4 ms of delay over two links and 7 copies of 8 KB, about 65-75 µs each at 1 Gbit, which the last node puts on its own link one after another (the parts arrive 79 µs apart at the median). Sent once to the stage's multicast address, a part crosses the last node's link once and the switch copies it ([compute.md](../compute.md#split-layers)). Replaying every all-reduce's ready times through a model of the links (one message per slot on each link, downlinks in arrival order) gave 779 µs for TCP (measured 853: the rest is threads and padding) and 554 µs for multicast; measured with multicast, 650.

TCP and multicast one after the other, 32 tokens, at the bandwidth cap; every run gives the same split's tokens in one process, bit for bit:

| nodes | device | TCP | multicast | network per all-reduce | waiting for the slowest |
|---|---|---|---|---|---|
| 1 stage of 8 | Pi 5 | 3.67 tok/s | 4.11 tok/s (+12%) | 0.84 → 0.62 ms | 0.38 → 0.33 ms |
| 1 stage of 8 | Pi 4 | 1.46 | 1.58 (+8%) | 0.85 → 0.64 | 1.26 → 1.15 |
| 2 stages of 4 | Pi 5 | 3.29 | 3.46 (+5%) | 0.61 → 0.52 | 0.39 → 0.36 |

`runs/engine/emu8-bytes-s8-spread-pi5-20261208-042726`, `emu8-bytes-s8-mcast-spread-pi5-20261208-042815`, `emu8-bytes-s8-spread-pi4-20261208-042900`, `emu8-bytes-s8-mcast-spread-pi4-20261208-043109`, `emu8-bytes-s4-spread-pi5-20261208-043254`, `emu8-bytes-s4-mcast-spread-pi5-20261208-043343`. The TCP run of one stage of 8 is faster than the same layout's 3.49 above, measured with three times the host noise (4% of the CPUs' time against 11%).

- The network part saves 0.22 ms per all-reduce with 8 nodes, 0.09 ms with 4: the more nodes, the more copies multicast spares.
- One stage of 8 also builds faster, 33.7 ms per token against 39.4 (Pi 4: 140 against 157): sending over TCP, the main thread copies each partial sum 7 times and wakes 7 sender threads, and that host work is padded to the Pi's speed. The last node is ready earlier by as much, so waiting for it shortens too.
- The network is now at multicast's bound: a partial sum crosses its sender's link and the switch once, and each downlink still takes the other 7 partial sums, one after another when nodes are ready at about the same time.
- Lost datagrams are pulled again over TCP: with 1% of packets lost on every link the tokens stay bit for bit (`emu8-bytes-s8-mcast-loss1-spread-pi5-20261208-042126`), slowly, as a 6-fragment datagram is lost whenever one of its fragments is and waits 50 ms before it is pulled.
- The performance model's all-reduces ([performance-model.md](performance-model.md)) assume TCP.

With 16 nodes in one stage (on CCD 0 and 1, kept graphs in both runs) the copies multicast spares double: TCP 3.01 tokens per second, multicast 3.82 (+27%; network per all-reduce 1.27 → 0.91 ms, waiting for the slowest 0.79 → 0.59), against 2.81 for the same layout in the calibration runs above (`runs/engine/emu16-bytes-s16-spread-pi5-20261208-053239`, `emu16-bytes-s16-mcast-spread-pi5-20261208-053331`, both bit for bit). Its network is now the downlinks' bound: each node takes the 15 other parts one after another, 0.97 ms in the model when the nodes are ready about together (measured 1.03). One stage of 16 stays slower than one of 8 (4.25): the same 80 all-reduces wait for twice the nodes and take in twice the parts.

## Kept graphs

After multicast, the host's work around a layer's three graphs was the next cost: per graph about 80 µs of a node's CPU on the host (building 8 µs, the allocator's plan 12, reading results back 23, the work between graphs 28 and the rest), 121 graphs per token, padded to a Pi 5's speed about 34 ms of a token's 243. Reading back and setting again the 32 KB residual stream four times a layer through the host took most of it. Decode steps now keep their graphs and the values between them stay in the node's memory ([compute.md](../compute.md#split-layers)); in one process the host's part of a step went from 1.85 to 0.66 ms.

One stage of 8 Pi 5 nodes, before and after in turn, twice, 32 tokens, at the bandwidth cap, every run the same split's tokens in one process bit for bit:

| | before | after |
|---|---|---|
| tokens per second | 3.94, 3.95 | 4.26, 4.24 (+8%) |
| building graphs and host work, per token and node | 35-36 ms | 18 ms |
| graph ops | 89.9 ms | 93.5 ms |

`runs/engine/emu8-bytes-s8-mcast-spread-pi5-20261208-051953`, `-052039`, `-052123`, `-052209` (host noise 9-11% in all four). A pipeline of 8 builds 10.6 ms per token instead of 16.1, 1% of its time (`emu8-bytes-h1-pi5-20261208-050027`, `-050142`).

- Graph ops take 3.7 ms more: the mixes' weights now come out as copies of their own (four small ops a layer) and every kept graph has its own buffer, so a step touches more memory.
- Keeping graphs is per sequence: with many requests in flight each one keeps its own (up to 4096 graphs in all, then they are dropped and built again).

## Hyper-connection ops

Of the graph ops on small tensors (about 21 ms of a token with one stage of 8 Pi 5 nodes), the hyper-connections' two fused ops took 60%: ggml's `DSV4_HC_POST` (the residual combine) and `DSV4_HC_PRE` (the gated mix) took about 50 µs of a host thread each on 2048 x 4 values, with the bandwidth capped or not. ggml loops over the output's elements and works out each one's place with 64-bit divisions; the mix also takes a sigmoid (`expf`) per element. OldNet runs both as ops of its own (`ggml_custom_4d`, `graph.cpp`): the same arithmetic per element in the same order, row by row. The combine now takes 4.9 µs; the mix still takes 47.5 µs, spent in its 8192 `expf`, which a vector version would not compute bit for bit as glibc's does (each timed alone in a node, one thread, CPU padded, the bandwidth not capped). To stay bit for bit with llama.cpp the combine must not fuse its multiply and add, which ggml's code leaves in separate blocks, and the mix must, as ggml's does.

One stage of 8 Pi 5 nodes, before and after in turn, twice, at the bandwidth cap, every run bit for bit: 4.36, 4.31 → 4.47, 4.51 tokens per second (+3.6%); graph ops 93.9 → 88.0 ms per token and node (`runs/engine/emu8-bytes-s8-mcast-spread-pi5-20261208-054720`, `-054802`, `-054844`, `-054926`).

Since the calibrated runs above, multicast, kept graphs and these ops make one stage of 8 Pi 5 nodes 22% faster measured in the same hour (3.67 → 4.49 tokens per second, the last two runs' mean), 29% against the calibrated 3.49.

## Where the rest goes

With multicast, kept graphs and OldNet's own hyper-connection ops, one stage of 8 Pi 5 nodes reads 878 MiB per token and node, 623 MiB of them parts every node holds whole: the hyper-connections' mixing matrices (12.3 MiB a layer, the FFN's in bf16), the router (2 MiB a layer, f32) and QSA's indexer. At 10 GB/s that is 65 ms of every node's token. Its all-reduces wait 0.24 ms for the slowest node after the mixer, where the nodes' work is even, and 0.42 ms after the experts.

- A faster network: on 10 Gbit links with 0.05 ms of delay the same layout gives 5.47 tokens per second against 4.49, an all-reduce's network 0.18 ms against 0.62, and waiting for the slowest node (0.20 and 0.43 ms) becomes the larger part (`runs/engine/emu8-bytes-s8-mcast-link10gbit-0.05ms-spread-pi5-20261208-063708`).
- Splitting the FFN's mix by its output and the router by its input would spare about 0.55 ms of reads a layer for one more all-reduce of 2 KB partial sums: on the fast links about 12 ms a token (6%), on the default ones a little slower. Not done.
- Balancing the experts: over a 7352-token prompt (`model-check --split 1 --routes-out`), a layer's 16 most chosen experts take 39% of its choices, and the busiest of 8 nodes holds 2.57 of a token's 8 experts on average. Placing the experts by how often they are chosen together brings it to 2.23, copying the 64 most chosen to a second node (540 MB more per node) to 2.03: 2-4 ms a token, fitted and measured on the same document's two halves. Not done.
