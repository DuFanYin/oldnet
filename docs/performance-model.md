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
- Queueing between requests (measured 4-8% below the bound).
