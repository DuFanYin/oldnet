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
| P, s | nodes a layer is split over; exchanges per layer when it is | -, 2 |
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
- Only splitting every layer over several nodes makes one request faster: 5.3 tokens per second with 6 nodes per layer here, 18 with 19 nodes per layer on the faster links. The link delay sets the limit: below 1/(4δLs) = 15.6 tokens per second at 0.2 ms, however many nodes.

## How small a node can be

One request, the weights spread evenly over N nodes (19.4 GiB in all, without the embeddings and the n-gram table, which stay with node 0 and on disk). Each layer is split over P nodes that compute their parts at once (P = 1: not split) and the N / P groups pass the hidden state along:

T(N) = min over P of T_c / P + L s (4δ + 2Pm/R + x + ε) [P > 1] + (N / P)(2δ + 32 KB / R + x + ε)

where x is what a message costs beyond the links, in three settings: Linux's defaults, one more round trip for TCP's small congestion window (x = 4δ: 1.46 ms per hop, measured 1.44); TCP tuned, the initial window at 64 segments (x = 0.26 ms: 0.92 ms per hop measured); and the links alone (x = 0). Against one node holding all the weights, and against the bound T_c / N (all N nodes reading at once, the network free):

![node size](figures/model_unit.svg)

| weights per node | nodes | layer pipeline: defaults / tuned / links alone | split layers: defaults / tuned / links alone | (of the bound) | split layers, 10 Gbit 0.05 ms, links alone |
|---|---|---|---|---|---|
| 2.4 GiB | 8 | 97 / 98 / 98% (measured 97%) | 138 / 166 / 184% | 17-23% | 456% |
| 1.3 GiB | 15 | 94 / 96 / 97% (measured 99%: two head nodes at once) | 137 / 165 / 183% | 9-12% | 553% |
| 0.47 GiB | 41 | 85 / 90 / 92% | 134 / 162 / 180% | 3-4% | 558% |
| 76 MiB | 256 | | 115 / 142 / 160% | 0.4-0.6% | 536% |
| 19 MiB | 1024 | | 86 / 107 / 124% | 0.1% | 476% |

- Passing the state along costs a hop per node: a pipeline keeps 85-92% at one layer per node (41 nodes), the smallest node a pipeline of whole layers has. Tuning TCP gains at most 7 points there.
- Splitting layers turns more nodes into more bandwidth for the same token, until each split's exchange costs more than it saves (6 nodes per layer here, 19 on the faster links). On these links it stays above one node's speed down to about 40 MiB per node with Linux's defaults, 15 MiB tuned.
- Most of the bandwidth waits on the network: with 8 nodes the split layers use 17-23% of what the nodes could read, with 41 nodes 3-4%. Link delay decides how small a node can usefully be: every split exchange costs a round trip, 80 per token, so there what a message costs beyond the links (TCP, waking the receiver, system calls) matters most.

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
- A split layer exchanges through one node (gather, then broadcast), with no overlap of exchange and compute. It assumes a layer's bytes split evenly; the attention layers have only 2 KV heads.
- Queueing between requests (measured 4-10% below the bound).
- Long context: the compute that grows with it (scanning the mask, scoring the pooled keys) is left out, only its bytes are counted.
- The software cost of a message is too small on the emulator: the nodes compute at the host's speed and times are divided by the dilation, while a Pi 5 core is several times slower. A pipeline sends a few dozen messages per token and barely notices; split layers exchange 80 times per token, so their emulated speed will be optimistic until the nodes' CPU is slowed to a Pi 5's.
