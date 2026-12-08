# Performance model: how fast decoding can get

Decoding is memory bound: a node's time for a step is the bytes it reads over its effective bandwidth, plus the network between nodes. Fitted on one engine run, this predicts a single request's time per token within 0.1% and gives the bounds below for layouts not built yet. Same emulated nodes as in [engine-results.md](engine-results.md); all times and rates are emulated.

Since 12-08 the emulated nodes are a device: a Raspberry Pi 5 or 4, its memory bandwidth and its CPU's speed ([engine-results.md](engine-results.md#nodes-with-a-raspberry-pi-5s-cpu)). The sections *One request* and *How small a node can be* use the model fitted per device on those runs, with the CPU per layer as terms of its own; *Fit* and *Many requests* are the earlier fit on nodes with the host's CPU (one node with all the weights: 2.74 tokens per second there, 2.18 as a Pi 5, 0.83 as a Pi 4).

![formulas](figures/model_formulas.svg)

| symbol | meaning | value |
|---|---|---|
| W_L, W_H | bytes read per token by the 40 layers, by the output head | 2597 MiB (dense 2058, routed experts 540), 523 MiB |
| d_l, e | dense part of layer l (mixer, hyper-connections, router, shared expert); one routed expert | 46-73 MiB; 1.69 MiB |
| L, E, n | layers, routed experts per layer, experts per token | 40, 256, 8 |
| b_L, b_H | effective bandwidth of a node computing layers, the output head (resctrl caps at 10 GB/s) | 8.74, 10.38 GB/s (fitted) |
| T_c | compute for one token, one request | 364.7 ms |
| τ_hop, ε | one hop (32 KB); per node and step: graph build, threads, sampling | 1.44 ms (fitted; 0.92 with initcwnd 64), 0.12 ms |
| δ, R, m | link delay, link rate, a hidden vector (2048 f32) | 0.2 ms, 1 Gbit, 8 KB |
| P, s, G | nodes a layer is split over; syncs per layer when it is; groups of P nodes | -, 2, - |
| r_l, k_l | split layers: bytes of layer l every node reads whole (mixing, router, norms, indexer, PLE); its K and V projections (a node holds one of the 2 KV heads) | 15-38 MiB; 2.1 MiB in QSA layers |
| m_P | split layers: a token's experts on the node holding the most of them, its 8 experts uniform over P nodes | 5.07, 3.51, 2.56, 2.02 for P = 2, 4, 8, 16 |
| c_1; c_r, c_s | per device: CPU per layer in a pipeline (graph ops, graph building, the host's work); split layers: per layer c_r + c_s / P (three graphs per layer) | Pi 5: 2.01 ms; 1.35, 1.05 ms. Pi 4: 6.43 ms; 4.70, 3.01 ms (fitted on P = 2, 4, 8) |
| b_L, b_H, b_S | per device: effective bandwidth of the memory-bound part of pipeline nodes (DeltaNet states in memory), of the head, of split nodes (their share of the states in cache) | Pi 5 (cap 10 GB/s): 8.42, 9.85, 8.66 GB/s. Pi 4 (cap 4): 3.36, 3.92, 3.47 GB/s |
| j_P | per device: waiting at a sync for the slowest of P nodes beyond its extra experts | Pi 5: 0.185 (P − 1) / 7 ms; Pi 4: 0.433 (P − 1) / 7 ms (fitted at P = 8) |
| k_P | nodes holding at least one of a token's 8 experts, if experts are spread over P nodes | 5.3 for P = 8 |
| w_i, t_i | bytes per token on node i, its time | |
| U(k) | distinct experts k tokens pick in a layer (uniform routing) | 57 for k = 8, 102 for k = 16 |

## Fit

![model and measured](figures/model_fit.svg)

- One request: 377.2 ms per token on 8 nodes (the run it is fitted on), 388.1 ms on 15 nodes against 387.7 measured.
- Requests in flight: the model is an upper bound; with 4 or more requests the measured throughput is 4-10% below it (nodes computing slower under load than alone, and queueing behind the slowest node).

## One request

![one request](figures/model_single.svg)

- A layer pipeline is never faster than one node with all the memory: 1/T_c = 2.18 tokens per second with a Pi 5's CPU (460 ms per token: 380 ms of memory-bound reads, 80 ms of CPU).
- Moving only the routed experts to other nodes does not help (the earlier fit): they are 17% of the bytes (540 of 3120 MiB per token), and every layer adds a round trip.
- Only splitting every layer over several nodes makes one request faster: 3.51 tokens per second with one group of 8 nodes (measured 3.49 at the bandwidth cap), 4.4 with 8-16 nodes on the faster links. Every node still reads the parts it holds whole (630 MiB per token, 76 ms), does their CPU work (L c_r = 54 ms) and pays two one-way syncs per layer (80 per token, at least 2δ each): below 1/(76 + 54 + 32 ms) = 6.2 tokens per second at 0.2 ms, however many nodes.

## How small a node can be

One request, the model spread over n nodes of one device. A layer pipeline (P = 1) passes the hidden state along, one hop per node: T(n) = T_c + n (τ_hop + ε), the head split over H nodes of its own computing at once. Split layers as built: T_P in the formulas above, G groups of P nodes, each group a range of layers split over its nodes, which sum their partial results twice a layer, one way to each other node; the last group's nodes hold the head's rows. Fitted per device on the 8-node pipeline and on split layers with P = 2, 4, 8:

| run | Pi 5: model | measured | Pi 4: model | measured |
|---|---|---|---|---|
| pipeline, 8 nodes | 473 ms | 473 ms | 1223 ms | 1223 ms |
| pipeline, 15 nodes (2 head nodes) | 457 ms | 456 ms | 1168 ms | 1135 ms |
| 7 groups of 2 (14 nodes) | 367 ms | 366 ms | 909 ms | 911 ms |
| 3 groups of 4 (12 nodes) | 299 ms | 287 ms | 727 ms | 706 ms |
| 1 group of 8 | 285 ms | 287 ms | 660 ms | 660 ms |
| 2 groups of 8 (16 nodes, not fitted) | 286 ms | 278 ms | 662 ms | 642 ms |
| 3 groups of 8 (24 nodes, not fitted) | 288 ms | 279 ms | 664 ms | 643 ms |

The engine splits a layer over at most 16 nodes (QSA has 16 query heads) and a group holds at least one layer, so n ≤ 640. For each node size the fastest layout whose largest node is no larger, against one node holding all the weights:

![node size](figures/model_unit.svg)

Each against one node of the same device holding all the weights (Pi 5 / Pi 4):

| largest node | pipeline | split layers | layout | measured | split layers, 10 Gbit 0.05 ms |
|---|---|---|---|---|---|
| 3 GiB | 97 / 99% (8 nodes) | 161 / 183% | 1 group of 8 | 160 / 183%; pipeline 97 / 99% | 202 / 204% |
| 2 GiB | 101 / 103% (15 nodes) | 161 / 182% | 2 groups of 8 | 166 / 188% (16 nodes, 1.55 GiB), 160 / 171% (12 nodes in groups of 4, 1.95 GiB); pipeline 101 / 106% | 202 / 204% |
| 1 GiB | 94 / 102% (41 nodes, one layer each, 0.94 GiB) | 159 / 181% | 4 groups of 8 | 165 / 188% (24 nodes, 1.04 GiB) | 201 / 203% |
| 0.5 GiB | | 156 / 180% | 7 groups of 8 | | 198 / 202% |
| 256 MiB | | 151 / 176% | 14 groups of 8 | | 192 / 199% |
| 128 MiB | | 129 / 166% | 22 groups of 16 | | 176 / 191% |
| 87 MiB | | 120 / 159% | 40 groups of 16 | | 160 / 187% |

- A pipeline stays near one node all the way to one layer per node (41 nodes): its hops cost little next to the 460 ms a token takes.
- Split layers stay well above one node down to the smallest node the engine can have (87 MiB, 640 nodes): groups of 8 down to 256 MiB, then groups of 16. The parts every node does whole (630 MiB of reads and 54 ms of CPU per token) and 80 syncs per token cap them.
- With one group of 8, a token's 287 ms: 116 ms of memory-bound reads, 106 ms of syncs (80 of 1.33 ms: 0.82 ms of network, 0.50 ms waiting for the slowest node), 43 ms of graph building and the host's work (121 graphs per node), 20 ms of graph ops ([engine-results.md](engine-results.md#nodes-with-a-raspberry-pi-5s-cpu)).
- The slower device gains more from splitting: its reads and CPU work take about 2.5 times as long while a sync's network costs the same, so the syncs are a smaller share of a token (25% with one group of 8, against 37% on a Pi 5) and smaller nodes lose less of the gain.
- The Pi 5's CPU ratio, from 2 and 3.5 to 4.35 and 5 (graph ops on its 4 cores, the rest on one, against one host thread), moves one group of 8 from 272 to 303 ms per token, but one node with all the weights as much: the percentages move by 1-3 points.

### How accurate it is

- The fit is close where it was fitted: the 8-node pipeline exactly, the split runs with P = 2, 4, 8 within 4%. Those runs set its parameters, so they are not a test. Fitting the CPU terms on two of the three P and predicting the third: Pi 5 −6.2%, +5.3%, −3.9% (P = 2, 4, 8 left out), Pi 4 −1.5%, +3.1%, −0.7%. The runs it never saw (16 and 24 nodes, 15-node pipelines) are within 3%. Within the runs, then, about 6%.
- Repeating a run moved it by about 1% (4.76, 4.80, 4.87 tokens per second for one group of 8 on a Pi 5); other users' load on the host varied from 2 to 16% of the CPUs.
- Beyond the runs it extrapolates: P = 16 (never run), more than 3 groups and up to 640 nodes, the faster links, all on one switch. The jitter of the slowest node, fitted at P = 8 and taken to grow with P, and the CPU per layer as c_r + c_s / P (its errors above alternate in sign: not quite linear in 1 / P) are the weakest parts there.
- The "measured" times are themselves corrected: the memory-bound time is scaled from the bandwidth MBM saw to the cap, and one node with all the weights is the model's (a 4 GB node cannot hold them). Both rest on the emulator: the devices' CPU ratios come from Geekbench, not from ggml on the devices; a Pi 4's bandwidth (4 GB/s) from community benchmarks.

## Long context

The 10 QSA layers read more as the context c grows. ggml's CPU attention scans the cache once per query head, skipping the positions the mask hides, so each of the 16 query heads reads its KV head's keys and values (1 KB per position) at the up to 2051 positions QSA keeps; it also reads every mask entry (2 bytes per position, per query head) and the indexer every pooled key (256 bytes per block of 4):

W_QSA(c) = 16 · min(c, 2051) · 1 KB + 16 · 2 · n_kv(c) + 256 · n_pool(c) per QSA layer and token

with n_kv the cache padded to 256 positions and n_pool the blocks padded to 64. A node has 2 MB of L3, so all of it comes from memory. One request on 15 nodes (the layers one after another) at its short-context time plus 10 · W_QSA(c) / b_L:

| context | per QSA layer | model | measured |
|---|---|---|---|
| 1.9K | 29.8 MiB | 404 ms | 398 ms |
| 7.4K | 32.7 MiB | 408 ms | 402 ms |
| 13K | 33.3 MiB | 408 ms | 412 ms |
| 64K | 38.1 MiB | 414 ms | 440 ms |

- From 2K on, the keys and values stop growing (2048 positions kept): by the bytes, a request at 64K is 12% slower than at short context. Measured it is 16% slower, 2.27 against 2.71 tokens per second: the compute that grows with the context, left out here, adds 2.6 ms per QSA layer at 64K (0.4 at 13K).
- At 64K, 336 MB of the 400 per token are the same keys and values read 8 times, once per query head sharing them. Reading them once per KV head would cut W_QSA to a quarter at 64K, a sixth at 13K.

## Many requests

![many requests](figures/model_throughput.svg)

- Layer pipeline: the node with the output head caps it at 16.6 tokens per second (measured 15.6 on 8 nodes, 16.2 on 15).
- Splitting the head by vocabulary rows over several nodes: 18.9 tokens per second with 8 nodes, 32 with 15 (measured 17.1 and 29.2, [engine-results.md](engine-results.md)), 96 from 48 nodes on, where one layer per node is the limit (layer 1, 87 MiB per token).
- The routed experts on nodes of their own add 18% beyond that (114).
- Batching (a node computes the step of k sequences at once, reading its dense weights once and each expert they pick once): with 16 sequences, 99.5 tokens per second on 8 nodes, 198 on 15, 543 from 48 nodes on.
- Batching and the experts on their own nodes together keep growing with the nodes: 381 tokens per second on 30, 717 on 60, 1590 on 128. On 30 nodes the links of the nodes holding the layers bind (each gets 8 expert outputs per token and layer); from 60 on, the expert nodes' reads.
- Each of these needs enough requests in flight: S ≥ X · T, the throughput times the time per token.

## What the model leaves out

- The fitted bandwidths belong to this host. The head node's 10.38 GB/s is above resctrl's 10 GB/s cap (its limits are approximate), and the head reads faster than layers (Q8_0 rows against Q4_K experts) because of how this CPU runs those kernels; `engine/plan.py` uses that ratio (1.19) to place the head.
- Compute: batching multiplies the arithmetic per byte read. The emulated nodes compute at the host's speed and a Pi 5 core is slower, so the batched bounds are optimistic.
- Routing is taken as uniform. Real routing is skewed: fewer distinct experts per batch (better for batching), uneven load on expert nodes (worse for them).
- Split layers: no overlap of the syncs and compute; experts routed uniformly (real routing is skewed, so the busiest node holds more); the slowest node's jitter fitted at P = 8 only.
- The Pi 5's CPU: from published benchmarks, not a Pi 5 (see [engine-results.md](engine-results.md#nodes-with-a-raspberry-pi-5s-cpu)); the kernel's network work on other CPUs and thread wake-ups are not slowed.
- Queueing between requests (measured 4-10% below the bound).
- Long context: the compute that grows with it (scanning the mask, scoring the pooled keys) is left out, only its bytes are counted.
- The earlier fit (host CPU) made a message's software cost too small; the Pi 5 CPU runs pad sending and receiving to the Pi 5's speed: a sync's network went from 0.79 to 0.82 ms.
