# Performance model: how fast decoding can get

Decoding is memory bound: a node's time for a step is the bytes it reads over its effective bandwidth, plus the network between nodes. Fitted on one engine run, this predicts a single request's time per token within 0.1% and gives the bounds below for layouts not built yet. Same emulated nodes as in [engine-results.md](engine-results.md); all times and rates are emulated.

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
| k_P | nodes holding at least one of a token's 8 experts, if experts are spread over P nodes | 5.3 for P = 8 |
| w_i, t_i | bytes per token on node i, its time | |
| U(k) | distinct experts k tokens pick in a layer (uniform routing) | 57 for k = 8, 102 for k = 16 |

## Fit

![model and measured](figures/model_fit.svg)

- One request: 377.2 ms per token on 8 nodes (the run it is fitted on), 388.1 ms on 15 nodes against 387.7 measured.
- Requests in flight: the model is an upper bound; with 4 or more requests the measured throughput is 4-10% below it (nodes computing slower under load than alone, and queueing behind the slowest node).

## One request

![one request](figures/model_single.svg)

- A layer pipeline is never faster than one node with all the memory: 1/T_c = 2.74 tokens per second.
- Moving only the routed experts to other nodes does not help: they are 17% of the bytes (540 of 3120 MiB per token), and every layer adds a round trip. At best 2.67 tokens per second on these links, 3.13 on 10 Gbit links with 0.05 ms delay.
- Only splitting every layer over several nodes makes one request faster: 4.9 tokens per second with one group of 8 nodes (measured 4.76 at the bandwidth cap, [engine-results.md](engine-results.md#split-layers)), 7.4 with 16 nodes on the faster links. Every node still reads the parts it holds whole (630 MiB per token, 76 ms) and every layer pays two one-way syncs (80 per token, at least 2δ each): below 1/(76 ms + 2δLs) = 9.3 tokens per second at 0.2 ms, however many nodes.

## How small a node can be

One request, the model spread over n nodes. A layer pipeline (P = 1) passes the hidden state along, one hop per node:

T(n) = T_c + n (2δ + 32 KB / R + x + ε)

Split layers, as built ([engine-results.md](engine-results.md#split-layers)): G groups of P nodes, each group a range of layers split over its nodes, which sum their partial results twice a layer, one way to each other node; the last group's nodes hold the head's rows:

T = Σ_l (r_l + k_l / 2 + (d_l − r_l − k_l) / P + m_P e) / b_L + W_H / (P b_H) + L s (2δ + (P − 1) m / R + x + ε) + G (τ_hop + ε)

where x is what a message costs beyond the links: Linux's defaults cost a pipeline hop one more round trip for TCP's small congestion window (x = 4δ: 1.46 ms per hop, measured 1.44; 0.92 ms with the initial window at 64 segments), and the links alone are x = 0. A split's partial sum (8 KB) fits TCP's initial window: the runs of split layers match the links alone within 2% (with their compute at the bandwidth cap). The engine splits a layer over at most 16 nodes (QSA has 16 query heads) and a group holds at least one layer, so n ≤ 640. For each node size the fastest layout whose largest node is no larger, against one node holding all the weights:

![node size](figures/model_unit.svg)

| largest node | pipeline: defaults / links alone | split layers: links alone (4δ) | layout | measured | split layers, 10 Gbit 0.05 ms |
|---|---|---|---|---|---|
| 3 GiB | 97 / 98% (8 nodes) | 178% (135%) | 1 group of 8 | 174%; pipeline 97% | 272% |
| 2 GiB | 94 / 97% (15 nodes) | 176% (135%) | 2 groups of 8 | 174% (16 nodes, 1.55 GiB); pipeline 99% | 272% |
| 1 GiB | 85 / 92% (41 nodes, one layer each) | 174% (133%) | 4 groups of 8 | 173% (24 nodes, 1.04 GiB) | 269% |
| 0.5 GiB | | 170% (131%) | 7 groups of 8 | | 263% |
| 256 MiB | | 162% (126%) | 14 groups of 8 | | 249% |
| 128 MiB | | 139% (112%) | 22 groups of 16 | | 218% |
| 87 MiB | | 126% (103%) | 40 groups of 16 | | 187% |

- A pipeline keeps 85-92% at one layer per node (41 nodes, the largest 0.94 GiB with its experts), the smallest node a pipeline of whole layers has.
- Split layers stay well above one node down to the smallest node the engine can have (87 MiB, 640 nodes): groups of 8 down to 256 MiB, then groups of 16. Two things cap them: the parts every node reads whole (630 MiB per token, as much as 5 layers) and 80 syncs per token, each at least half a round trip on the links.
- The experts are spread unevenly: a layer waits for the node with the most of a token's 8 experts, 2.56 of them with 8 nodes against 1 if they were even.
- What a message costs beyond the links decides the band: 4δ per sync would cost 23-43 points. On real nodes, slower than the host's cores, the software cost of a sync is larger than on the emulator.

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
- Split layers: no overlap of the syncs and compute; experts routed uniformly (real routing is skewed, so the busiest node holds more); a group's nodes computing at the same speed.
- Queueing between requests (measured 4-10% below the bound).
- Long context: the compute that grows with it (scanning the mask, scoring the pooled keys) is left out, only its bytes are counted.
- The software cost of a message is too small on the emulator: the nodes compute at the host's speed and times are divided by the dilation, while a Pi 5 core is several times slower. A pipeline sends a few dozen messages per token and barely notices; split layers exchange 80 times per token, so their emulated speed will be optimistic until the nodes' CPU is slowed to a Pi 5's.
