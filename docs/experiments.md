# The experiments

`experiments/` runs the system: it starts the runtime's node processes and clients, on this host or on the emulator, makes faults, checks the tokens against one process, and says where the memory and the time went; it also checks the model on one node against llama.cpp, and runs llama.cpp's own RPC as the baseline. `analysis/` computes layouts, the performance model and the odds of surviving, and draws the figures; some of it reads the first phase's runs (`runs/engine/`). Everything runs inside the `oldnet` container from the repository's root, as `uv run -m experiments.<module>` or `uv run -m analysis.<module>` (the emulated runs as root). The system itself is [system.md](system.md); the emulator under it, [emulator.md](emulator.md); the protocol of a whole run in one process, [simulation.md](simulation.md).

| module | what |
|---|---|
| `experiments.run` | one run of the runtime's node processes (`runtime/`) and clients, checked bit for bit against one process: on this host, or on the emulator (`--emulate duo256m`); faults; each node's memory, what it sent and pulled, its steps' time, the shards fetched and loaded |
| `experiments.model_check` | builds the C++, makes llama.cpp's reference outputs, runs `model-check`: the model on one node against llama.cpp |
| `experiments.baseline_llama` | llama.cpp's RPC over the same nodes, the baseline ([results/baseline.md](results/baseline.md)) |
| `analysis.layouts` | the first phase's layouts (a pipeline's ranges of layers, the output head's rows, stages) from the bytes each layer reads and stores (`model-info --costs`), for `speed_model` and `figures` |
| `analysis.analyze` | the first phase's runs: token rates, and where a token's time went from the nodes' traces |
| `analysis.speed_model` | the performance model fitted on the first phase's runs ([results/performance-model.md](results/performance-model.md)) |
| `analysis.survival_odds` | the odds that the requests can still be completed when a fraction of the nodes is killed at once, computed exactly for the protocol's layout (checked against every kill set of small layouts and random draws), the fraction that can be killed against the number of nodes, and kill sets drawn for runs (`--draw`) |
| `analysis.figures`, `analysis.topologies_figure` | the figures in `docs/figures/` |

## Runs of the runtime (`experiments.run`)

```bash
docker exec oldnet python3 -m experiments.run --stages 2 --P 2 --replicas 2 --prompt p0 --prompt long0:150 --n-gen 32
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 14 --P 16 --nodes 240 --storage-mbs 20 --n-gen 32
```

The module's docstring has every option. A run lays G stages of P shards over N nodes (`--replicas` of each shard, or `--nodes`), writes the plan (`runtime/plan.h`), starts the nodes and waits until every one is ready, then starts one client a prompt, all at once (`--start K@T`: request K at T seconds). Faults are given in seconds after the clients start, of a node or a set of them (`0-3,7`): `kill:I@T`, `restart:I@T` (its storage kept, its memory empty), `stop:I@T1-T2`; they are checked, with the other options, before anything starts. A run passes when every request got the reference's tokens; with `--stops`, when the faults leave a shard no node can serve (a kill set drawn with `analysis.survival_odds --draw N C K SEED --want infeasible`), every request must end at the clients' `--timeout` with fewer tokens, each the reference's.

Where the processes run:

- On this host every node is a process at the host's address: at most 32 without the owner's approval.
- With `--emulate DEVICE` every node and client is in a network namespace and cgroup of its own, with the device's memory (`--node-mem`), on one switch with the device's link (`--loss`), its CPU work padded to the device's (the plan's `pad` line). Only a device emulated in real time is taken (dilation 1: `duo256m`), or `host` (the network only). The hardware threads of `--cpus` (CCD 0-2's 45 by default) are shared in turn: a stage's nodes compute at once (the first node of each shard pushes, the others compute the same steps), so in each stage the first nodes are each alone on a core and the others on the threads of other cores, one a thread, or two where the threads are too few (512 nodes: stages 0-3 have 48 nodes on 45 threads), two nodes of one shard first; the emulator is brought up with two rows of the threads more than the processes, so that the threads run out evenly (checked before the nodes start). The others' steps are no token's until a first node is gone and one of them takes over; from then on that stage's step can take up to twice as long, on a thread with another node of the stage or a core whose other thread has one: measured times after a node took over are an upper bound (the run's log names the pairs). Memory bandwidth is capped by resctrl, one stage a set of threads: the nodes on the same threads take turns, so the stage's cap holds for whichever of them runs (`emulator/topo.py`, `rdt_stages`). With `--pad-sleep` the padding is slept ([compute.md](compute.md#nodes-as-devices)) and none of that holds: no bandwidth cap, a burner on each thread, and each stage's nodes spread evenly over the threads (`placement_slept`; the log gives the most of a stage on one thread). Give `--cpus` one thread of each core (e.g. `--cpus 1-7`): a busy other thread slows a node's CPU work. `network.json` says which process runs in which of the emulator's nodes. At most 516 processes, nodes and clients: the owner approved 512 nodes (2026-12-11).

A shard a node's storage does not hold is fetched from a node that stores it over the network, as many bytes as the shard has, the lazy tensors read on demand (the n-gram table, the token embeddings) included (`runtime/fetch.h`); `--storage-mbs` bounds the read at load, which leaves them out. Every process's log counts from the same moment (the plan's `log_t0`); the faults' lines give that time too.

A run passes when every request got the tokens of the same model split over P ranks of one process (`model-check --gen`, `runs/ref/runtime/`: every layer split as the nodes split it, the prompt cut into the same steps, each rank with a node's threads, since ggml's attention over 512 positions and more adds its pieces in an order that depends on the thread count), no node logged `WRONG` and none ended by itself. A run whose requests end before one of its faults is due fails: it did not test what it was asked to. A node that ends before it is ready stops the run, with how it ended and, emulated, its cgroup's oom kills and most memory. `--break-sum 1|2` makes every node add an all-reduce's parts in the reverse order, or each sum one unit in the last place off: a broken run, to check the check.

The run cleans up however it ends: Ctrl-C, SIGTERM or SIGHUP stop every node and client and take the emulator down, and a second signal does not cut that short. The nodes' checkpoints are removed at the end; they can be large.

`runs/runtime/<time>-<name>/`: the plan, every node's log and storage (`n<i>/`), the clients' tokens and times, `summary.txt`, `mem.tsv` (each node's memory over the run), `counts.tsv` (what each node sent and pulled, and its steps' time).

## What a run measures

- Each request: the same tokens or not, the first token's time, the time a token, the longest pause and before which token, recomputations and shards assigned.
- Memory, from when every node is ready: each process's peak resident memory (reset then), its resident memory over the run and once loaded; emulated, its cgroup's anonymous and socket memory too, and whether it was killed for memory.
- What the nodes sent (TCP, UDP, multicast; dropped going out), the values pushed, by rule L too, and answered, the checkpoints pushed and answered, and how the nodes pulled values (each node's `counts` lines, which it writes when asked with SIGUSR1).
- Where a step's time goes (`StepTimes`, `runtime/compute.h`), for decode and prompt steps apart: computing, at the all-reduces waiting for the other ranks' partial sums, and waiting for the CPU while another request's step is on it. The summary gives a token's time so split, each stage's nodes averaged and summed over the stages. With `--pad-sleep`, how late the nodes woke from their padding, in all and the most a node, against their computing time (`late_s` in `counts.tsv`): over about 1% the threads were too few, and the steps' times are too long.
- Each shard fetched and loaded, and how long it took; emulated, the CPU others used on the run's threads meanwhile.

resctrl's cap does not hold for a node that reads in bursts of a few milliseconds ([results/emulator-checks.md](results/emulator-checks.md#bursts-burst)), as split layers' nodes do: an emulated node's memory-bound work can be faster than the device's. The first phase's `analysis.analyze` corrected for it with each node's resctrl monitoring counter ("at the cap"); `experiments.run` does not.

## Checks

- `experiments.run`: the tokens, bit for bit, against one process split the same way (above).
- `experiments.model_check`: the model on one node against llama.cpp's greedy tokens and saved tensors (`runs/ref/`): with the weights mapped, loaded as a node loads them, and layer by layer; `--split` also split layers in one process; `--long` long prompts.
- `ctest` in `build/`: `protocol-tests` (the protocol's rules), `runtime-tests` (fetching a shard from another node, a node's storage of checkpoints) and `simulation-suite` (`simulate --suite`: the simulation's scenarios, [simulation.md](simulation.md)).

## Figures

`docker exec oldnet uv run --group plots -m analysis.figures` draws `docs/figures/` from the first phase's runs under `runs/`: the emulator's checks, the baseline, the throughput, the first part's runs (`fewest_nodes*.svg`); `analysis.speed_model` draws the performance model's (`model_*.svg`). Every figure names the runs it comes from in its footer.
