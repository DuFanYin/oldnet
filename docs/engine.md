# The engine

swarm's own engine (`engine/`) runs Qwen4-35B-A3B Q4_K_M over many small nodes, CPU only, on the ggml of llama.cpp `dd3417b`. Nodes hold ranges of layers in a pipeline, rows of the output head, or shares of every layer of a range (split layers); node 0 takes the client's requests. Results: [engine-results.md](engine-results.md).

## Code

`engine/src`, one program per role:

| layer | files |
|---|---|
| reading the model | `gguf_model` (GGUF files and metadata), `weights` (a node's tensors, mapped or in its own memory, a share of them with split layers) |
| computing | `model` (hyper-parameters, loading a node's part, a sequence's state), `graph` (the model's ops on ggml), `runner` (one step: one graph, or three per layer cut at the syncs; decode steps' graphs kept), `pad` (emulating a slower CPU) |
| the plan | `plan` (the plan file `engine/plan.py` writes, who does what, where each node's messages go) |
| a node | `node` (messages, syncs, the main loop), `net` (connections, sender threads, the trace) |
| programs | `main.cpp` (`swarm-node`: a node of a run, the checks, `--costs` for `plan.py`), `client.cpp` (`swarm-client`), `tools/dump_ref.cpp` (`dump-ref`: llama.cpp's reference outputs) |
| checks | `check` (the engine against llama.cpp's tensors and tokens) |

The Python beside it, run from the repository's root with `uv run -m engine.<module>`: `plan` (layouts and plan files), `run` (a run on local processes or emulated nodes, with the client), `check` (build, references, checks), `analyze` (where the time goes).

## Correctness

The engine follows llama.cpp's graph for this model on the same ggml: the fused hyper-connection ops (run as ops of the engine's own with ggml's arithmetic, faster: [engine-results.md](engine-results.md#hyper-connection-ops)), the routed experts in `CPU_REPACK`, QSA with its indexer (see Long context below), prompts in pieces of 512 tokens as llama.cpp's ubatch. `engine/check.py` compares with llama.cpp's tensors and greedy tokens: every saved tensor of the prefill and the first decode steps, with the weights mapped, loaded as a node loads them, and layer by layer.

## Pipeline

Each node holds a contiguous range of layers and passes the hyper-connection residual (32 KB per token) straight to the next node; the last node samples and sends the token back to node 0. Layers are split so that the largest per-token read is as small as possible (`engine/plan.py`).

Requests in flight fill the pipeline: while one sequence's step is on node 3, another's is on node 5. Each node still computes one sequence at a time (no batching).

## Splitting the output head

The output head can go to nodes of its own, split by rows (token ids). The last node with layers sends the last position's state (32 KB) to each of them; each sends its best token and that token's logit to node 0, which takes the best one: the same token as greedy sampling over all logits, so every token still equals llama.cpp's. `engine/plan.py` picks the number of head nodes that makes the slowest node fastest.

## Long context

QSA, the model's attention in 10 of its 40 layers, keeps 2048 positions per token: an indexer (4 heads of 128) scores every block of 4 positions with a pooled key, the 512 best blocks and the token's incomplete block stay visible, a mask hides the rest. The engine computes it as llama.cpp does: the raw and pooled indexer keys cached in f16, `ggml_lightning_indexer`, `ggml_top_k`, `ggml_top_k_mask`, and the cache padded to 256 positions.

## Split layers

Below one layer per node (0.47 GiB) a pipeline has no smaller node, and a pipeline is never faster than one node with all the weights. Splitting layers answers both: a group of P nodes holds a range of layers, each node a share of every layer of it, and the P nodes compute each token's step together; groups pass the hidden state along as pipeline nodes do (`run.py --split-layers P`).

- A node holds the Gated DeltaNet's key heads 16/P and the value heads that use them, QSA's query heads 16/P with the one KV head they share (its K, V and cache), 256/P routed experts and 1/P of the shared expert's inner rows; the hyper-connection mixing, the router, the norms, the indexer and the PLE layer every node holds and computes whole (630 MiB per token in all). The last group's nodes hold the output head by rows.
- Two syncs per layer, after the mixer and after the experts: every node sends its partial sum (8 KB per token) to the others and adds all P in rank order, so every node of a group ends a step with the same hidden state, bit for bit.
- How a partial sum goes out: on emulated nodes, once, to the group's multicast address (`run.py --sync multicast`, the default): the switch copies it to the other nodes, where over TCP the last node to be ready had to put P - 1 copies on its own link one after another, the most of a sync's network time. A part that does not fit one datagram (a prompt's piece) still goes over TCP to each node; one that does not come within 50 ms is asked for again over TCP, so a lost datagram costs time, not correctness. Local processes use TCP.
- A layer runs as three graphs cut at the syncs; the router's experts come back to the host, which keeps the node's own. A node holding whole layers runs the same ops as one graph per step; split over 1 node, the three graphs per layer give llama.cpp's numbers bit for bit, which checks the cut.
- Decode steps keep their graphs (`runner.cpp`): every graph is built once per sequence, place and step shape (the cells attention reads, QSA's pooled blocks, the node's experts per token), with an allocator and buffer of its own, and run again with new inputs; what changes from step to step (positions, the cells keys and values go to, tokens, experts) comes in as inputs. Between a layer's graphs only the parts and the router's choice go through the host: the next graph reads the residual stream and the mixes straight from the buffer of the one before. Prompt pieces build their graphs each time and carry those values in buffers of the node's own.
- Node 0 alone orders group 0's steps: the last group's nodes send their best token to node 0, which hands the rest of group 0 each request and each next token over one connection per node; with several requests in flight, nodes deciding on their own could start different steps and wait for each other's partial sums forever.
- ggml's repacked expert product (CPU_REPACK `mul_mat_id`) computes wrong results when a token lists the same expert twice, which llama.cpp never does; a node pads a token's experts with ones it does not use.
- Summed in another order than llama.cpp's, the numbers round differently; `run.py --check` compares a run with the same split in one process, bit for bit.

## Nodes as devices

The emulator slows memory bandwidth, not the CPU: dilation divides wall-clock times, so in emulated time a node has four host threads' worth of CPU, several times a Raspberry Pi 5's. Memory-bound products are unaffected (the bandwidth cap stands for the device's), but graph ops on small tensors, graph building, the host's work and every message's system calls would run too fast. `run.py --device pi5` (the default for emulated nodes) or `pi4` pads them to the device's speed (`sim/devices.py`):

- How much slower: from published benchmarks, as no Pi 5 was at hand. Geekbench 6 single-core: Pi 5 770 (the Raspberry Pi blog, over a hundred runs), the host's Threadripper PRO 9975WX about 3350, so 4.35 for single-threaded work; multi-core: Pi 5 1600, so 2.1 for graph ops on the Pi's 4 cores against one host thread. Arm measured 13.8 GB/s of sustained reads on a Pi 5 (11.8 for decoding): the nodes' 10 GB/s stays. A Pi 4: memory bandwidth 4 GB/s (STREAM 3.4-3.8 GB/s and RAMspeed 4.2-4.4 GB/s on OpenBenchmarking; a 1.2 GB model decodes 2.5 times slower than on a Pi 5), CPU 2.2 times slower than a Pi 5 on its 4 cores and 2.4 times on one (the Raspberry Pi blog).
- How: work taking t of a thread's CPU on the host has to take ratio x 4 x t of wall clock (dilation 4), so a node waits (ratio x 4 - 1) x t more. Graphs run op by op (the same numbers, bit for bit); after each op other than a product reading weights the node spins for the padding, after taking off the time the op's data takes from memory when it does not fit a core's cache (512 KB, a Pi 5's L2: a DeltaNet state on a node with all its heads). The rest of the main thread's CPU is padded before each graph and before each message out; sending and receiving threads sleep for theirs (on a Pi 5 they run on other cores). Not slowed: the kernel's network work on other CPUs, thread wake-ups.
- Memory-bound time: products reading weights and ops on data beyond the cache, measured per step; resctrl's cap lets the bursts between padded ops through, so the bandwidth over that time is scaled to the cap (below).

## Measuring

Every node writes a trace (`net.h`): each message received and sent on the clock all nodes share, and per step its graph build, compute, graphs, time waiting for partial sums and, with the CPU padded, the padding and the memory-bound time (`StepTimes` in `runner.h`). `engine/analyze.py` puts them together: the critical path of a pipeline's token (computes, hops, waiting for a busy node), a split group's time and each sync's network and waiting for the slowest node.

resctrl's cap does not hold for a node that reads in bursts of a few milliseconds ([emulator-results.md](emulator-results.md#bursts-burst)), as nodes of split layers and nodes with the CPU padded do. Each node's resctrl monitoring counter gives the bandwidth it read at while computing; its memory-bound time is scaled to the cap and the time per token corrected ("at the cap").
