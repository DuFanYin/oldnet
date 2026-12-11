# Baseline: llama.cpp RPC

Qwen4-35B-A3B split over 8 and 15 emulated Raspberry Pi 5-class nodes with llama.cpp's RPC backend, 2026-12-07. It shows what an existing tool achieves on this kind of cluster, and where its time goes. Raw output is under `runs/baseline/` (not tracked).

![llama.cpp RPC results](../figures/llama_rpc.svg)

## Setup

- Model: ggml-org `Qwen4-35B-A3B-GGUF`, `Q4_K_M` (30.6 GiB: routed experts Q4_K 16.9 GiB, n-gram table IQ4_NL 10.75 GiB, attention and shared experts Q8_0). About 3.05 GiB of weights are read per generated token: 2.6 GiB in the 40 layers (61-87 MiB each, with the 8 routed experts of 256) and 523 MiB in the output layer.
- llama.cpp `dd3417b` (2026-12-07), built with `-DGGML_RPC=ON`; `llama-bench` with a 128-token prompt (prefill) and 32 generated tokens (decode), 2 repetitions each.
- Nodes ([emulator.md](../emulator.md)): one hardware thread each on CCD 0, memory bandwidth capped by resctrl at 10 GB/s ÷ 4 = 2.5 GB/s and 2 MB of L3; one switch (star), access links 1 Gbit and 0.2 ms; time dilation 4. All rates below are emulated tokens per second (wall-clock rate × 4).
- Node 0 runs `llama-bench`, holds the model file, the embeddings and the n-gram table (read from disk on demand), and computes the first k = 40 ÷ nodes layers (`-ngl 41-k`). Every other node runs `ggml-rpc-server -c` and gets an equal share of the remaining layers and the output layer (`-ts 1/1/...`).
- llama.cpp moves every activation through node 0: two rpc-servers cannot copy tensors to each other, so at each layer boundary node 0 fetches the output from one node and sends it to the next.
- Reference: one pi5-class node with memory for the whole model and no network.
- The rpc-servers keep received tensors in a local cache, filled once over undilated links (`--warm`); measured runs then send only hashes and small tensors.

## Results

| configuration | prefill | decode | raw output |
|---|---|---|---|
| 1 node, whole model | 47.7 | 2.80 | `single-pi-20261207-112730` |
| 8 nodes, layer split | 35.7 | 2.43 | `rpc8-layer-20261207-113002` |
| 8 nodes, layer split, 0 ms links | 35.8 | 2.56 | `rpc8-layer-nodelay-20261207-113948` |
| 15 nodes, layer split | 28.2 | 2.30 | `rpc15-layer-20261207-113440` |
| 15 nodes, layer split, 0 ms links | 28.6 | 2.55 | `rpc15-layer-nodelay-20261207-114415` |
| 8 nodes, tensor split | 5.26 | 0.14 | `rpc8-tensor-20261207-114900` |

Repetitions agreed within 0.5% for decode and 3% for prefill; host noise on the experiment's CPUs was 4-16%.

- Splitting does not make a single request faster. Decode goes through the layers one after another, so the nodes take turns and the total weight read per token stays the same: 8 nodes decode 13% slower than one node holding the whole model, 15 nodes 18% slower.
- More nodes make it slower, and all of the difference is link latency. With 0 ms links 8 and 15 nodes decode at the same rate (2.56, 2.55). The 0.2 ms links cost 5% at 8 nodes and 10% at 15: about 2.9 ms of emulated time per node per token, from the round trips through node 0.
- Prefill is computed in batches and is less sensitive to latency (under 1%), but also slows as nodes are added (36 → 28): more boundaries, each relayed through node 0.
- Tensor split is 17x slower in decode: every layer needs an all-reduce, relayed through node 0. The 8-node run sent 69 GiB from node 0, 53 GiB of it besides the 16 GiB of weights. The 15-node run was not measured: it would take over an hour and can only be slower.
- Memory: the most loaded node peaked at 3.2 GiB with 8 nodes (5 layers) and 1.6 GiB with 15 (3 layers); node 0 at 2.3 and 1.4 GiB.

## Limits

- llama.cpp supports at most 16 devices (`llama_max_devices()` returns 16), so llama.cpp RPC can use 17 nodes at most. On the host, nodes with their own thread and bandwidth cap fit 15 to a CCD.
- Extrapolating the latency cost (2.9 ms per node per token), 30 nodes would decode near 2.1 tokens per second and 60 near 1.8.
- Prefill is partly compute-bound, and the emulation does not cap compute: prefill rates are higher than on real Pi 5 machines.
- Without the resctrl caps the same 8-node run decoded at 17.6 tokens per second: a node running alone took the whole CCD's bandwidth. See [emulator-checks.md](emulator-checks.md).

## Conclusion

llama.cpp RPC runs the model on these nodes, at about 2.3-2.4 tokens per second, but only as a way to fit a model that one node cannot hold: it is never faster than one node, it gets slower with every node added, and its star-shaped relay through node 0 rules out tensor parallelism. A useful design for many small nodes has to pass activations directly between nodes and keep several nodes busy at once, for example with several requests in flight.
