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
