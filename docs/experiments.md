# The experiments

`experiments/` runs the system and sets what it did against what it should have done. That comes from three places, one part of the module each: a reference run of the same split in one process (`run/`), llama.cpp (`llama/`), and what can be computed without running (`predict/`). `figures/` draws the figures in `docs/figures/`, in one style.

Everything runs inside the `oldnet` container from the repository's root, as `uv run -m experiments.<module>` (emulated runs as root), and the C++ programs from `build/`. See also [system.md](system.md) for the system, [emulator.md](emulator.md) for the emulator, and [simulation/](simulation/README.md) for the simulator.

| part | what it does |
|---|---|
| `experiments.run` | one run of the system's nodes and requesters, checked bit for bit against a reference, on the host or on the emulator, with faults if asked; `calibrate` measures the device's costs before an emulated run |
| `experiments.llama.model_check` | builds the C++, makes llama.cpp's reference outputs (`dump-ref`), and compares the model with them (`model-check`) |
| `experiments.llama.baseline` | llama.cpp's RPC backend on the same kind of nodes ([results/baseline.md](results/baseline.md)) |
| `survival-odds` (`experiments/predict/`) | the exact probability that the requests still finish when nodes are killed at once; kill sets for runs (`--draw`) |
| `model-info` (`experiments/predict/`) | a node's memory by the plan, for every layout (`--layouts`) or a run's plan (`--budget`); the model on a layout as the simulator takes it (`--sim-profile`); a device's lines of a run's plan (`--device`) |
| `pad-bench` (`experiments/bench/`) | the padding's costs, measured |
| `experiments.figures` | the figures in `docs/figures/` |

## Runs of the runtime (`experiments.run`)

```bash
docker exec oldnet uv run -m experiments.run --stages 2 --P 2 --replication 2 --prompt p0 --prompt long0:150
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --P 16 --store 5 --nodes 641 --n-gen 32
```

Every option is described in the package's docstring (`experiments/run/__init__.py`).

### What a run does

1. It lays out G stages of P shards over the nodes (`--replication` nodes of each shard and one node more, for the coordinator, or `--nodes` in all, at least S + 1) and writes the plan that every process reads (`runtime/run_plan.h`).
2. It checks everything before starting anything: the options, the faults, and the memory. A layout whose heaviest node does not fit the device's memory by its budget ([compute.md](compute.md#memory)), or whose sockets need more than the device allows, is refused, with the budget printed (`budget.txt`).
3. It starts the nodes and waits until every one is ready, then starts one requester per prompt, all at once (or `--start K@T`: request K at T seconds); the nodes compute `requests_at_once` of them at a time, the others wait. The coordinator is a role that one of the nodes takes on ([protocol.md](protocol.md#the-coordinators-role)).
4. It injects the faults, timed in seconds after the requesters start, on one node or a set (`0-3,7`): `kill:I@T`; `restart:I@T`, which keeps the node's storage but empties its memory; and `stop:I@T1-T2`.

`--node-mem fits:K` gives the nodes the least memory in which K chunks of a prompt in flight still fit, to test that nodes keep to what their memory allows.

### When a run passes

A run passes when every request got exactly the reference's tokens, no node logged `WRONG`, no node ended by itself, and every node kept to the number of chunks in flight its budget allows. The reference is the same model split the same way in one process (`model-check --gen`), with the prompt cut into the same steps and each rank using a node's thread count, since ggml adds up the threads' parts of attention in an order that depends on it.

A run whose requests finish before one of its faults is due fails, since it did not test what it was asked to. With `--stops`, the faults are drawn so that some shard has no node left that can serve it (`survival-odds --draw ... --want infeasible`); then every request must stop at the requesters' `--timeout` with fewer tokens, each one still right. That the check catches a wrong run is itself checked: `tests/check.sh --local` builds the nodes with every all-reduce's sum one unit in the last place off (`tests/mutations/broken_sums.patch`), and that run must fail.

### On the host, or emulated

- **On the host**, every node is a plain process at the host's address. The loopback gives a link no rate of its own; the protocol's link up gives it its rate (20 Mbit/s, `--up-mbit`), as on the device, in the simulator and in the emulator ([protocol.md](protocol.md#in-flight)): what a node sends leaves a segment at a time, at the link's rate. Its link down is not paced, and nothing is delayed between nodes. A node's compute runs at the host's speed on the hardware thread its loop runs on, so the loop now and then wakes late, and the link up finds itself idle while something waits ([Network](#what-a-run-measures), below).
- **With `--emulate DEVICE`**, every node and requester gets its own network namespace and cgroup with the device's memory (a device's coordinator endpoint is in its node's, at another port), each with its own link to a router that stands for the wide-area network: 20 Mbit/s up and 100 down, 20 ms one way, a jitter of 2 ms on average (`--up-mbit`, `--down-mbit`, `--delay-ms`, `--jitter-ms`; `--loss` the packets lost, 0.1% at random unless given, `--burst` makes it come in runs; [emulator.md](emulator.md#network)). Each node charges itself the device's CPU, memory and storage time ([compute.md](compute.md#nodes-as-devices)), from the device's numbers in `device/spec.h` (`model-info --device`); the storage is the Duo 256M's microSD card (20 MB/s, 0.5 ms per read or write) unless `--storage-mbs` and `--storage-ms` say otherwise. Nodes keep the device's graph cache (`--graph-cap`, 16 MiB for the Duo 256M). The device is `duo256m`, or `host` for the network alone. `--dilation D` runs the whole system D times slower than its devices when the host has too few threads for a run in real time; every time given and reported stays the device's ([emulator.md](emulator.md#time-dilation)). A run takes at most 1124 processes: 1120 nodes and their requesters.

**Threads.** Emulated nodes share the hardware threads given by `--cpus`, in turn, each stage's nodes spread evenly over them, with a burner on each thread to keep its core from clocking down. By default it is one thread of each core of the first three CCDs, except the container's first core, which is left to the run itself. Both threads of a core may be given: a node's device time does not depend on the host's CPU time ([compute.md](compute.md#the-host-underneath)), so anything on a core's other thread only makes its steps end later than due, which the report counts.

**Timed runs** lock the cores to one clock (`emulator/freq_lock.sh`, [emulator.md](emulator.md#cpu)). The tables of the device's costs, the matrix products' and the other ops', are measured once, before the emulator is up, on the core whose two threads were least busy (`calibrate`); every node takes them from the plan. The run records how busy each node thread's sibling was and flags any above 10%.

### Shards, tables and storage

A shard that a node's storage does not hold is pulled into it by the protocol, in ranges, of the nodes that store it, then loaded from it ([protocol.md](protocol.md#shards)); the storage writes the ranges at its speed (their bytes are the model file's, not kept). The two tables read a few rows at a time are not pulled: a node of a stage that reads them, without its own copy, has each step's rows of one that has, which reads them of its storage ([protocol.md](protocol.md#tables)). The storage's speed bounds the load from storage, a shard's ranges read and written, the writing and reading back of checkpoints, and the reading of table rows.

Every process's log counts time from the same moment (the plan's `log_t0`), and so do the fault lines.

### What a run leaves

A run cleans up however it ends: Ctrl-C or a termination signal stops every node and requester and takes the emulator down, and a second signal does not cut that short. The nodes' checkpoints are removed at the end, since they can be large.

Its directory, `runs/runtime/<time>-<name>/`, holds:

| file | what |
|---|---|
| the plan, `budget.txt` | the run's plan, and a node's memory budget, stage by stage and item by item |
| `n<i>/` | each node's log and storage |
| `requester<k>.out`, `requester<k>.log` | each request's tokens and their times, and its requester's log |
| `run.log` | everything the run printed |
| `summary.txt` | the command, the threads, the placement, the faults, then the report |
| `seen.json` | what only the running run saw: how long the requests took, nodes that ended or were killed for memory, the CPU others used |
| `mem.tsv` | each node's memory over the run |
| `counts.tsv` | what each node sent and pulled, and its steps' times |

`experiments.run --report DIR` writes a run's report again from its files, for instance after the report changed.

## What a run measures

- **Each request:** whether the tokens are right, the time to the first token, the time per token, the longest pause and before which token, the recomputations and the shards given a new node, and the nodes whose devices held its coordinator (all three from the nodes' logs).
- **Memory**, from when every node is ready: each process's peak and its memory over the run; emulated, its cgroup's memory, whether it was killed for memory, and the node closest to its budget, against that budget.
- **Network:** what the nodes sent (datagrams), how often and how long their links up were found idle by what waited for them, the values pushed and pulled, the checkpoints, and the values put together from pieces. Each node writes its counts every 10 s and when sent `SIGUSR1` (`counts net`, `counts protocol`, `counts steps`; the device's coordinator endpoint has a `counts net` line of its own); the last ones are in `counts.tsv`.
- **Where a step's time goes** (`StepCounts`, `runtime/node/compute.h`), for decode and prompt steps separately: computing, waiting at the all-reduces for the other ranks, and waiting for the CPU while another request's step uses it. The summary splits a token's time this way, stage by stage. It also gives how late the nodes woke from their charged time: above about 1%, the host's threads were too few and the times are too long. And the table-row reads, how many were read ahead, and how long a step waited for them.
- **Shards** fetched and loaded, and how long each took; emulated, how busy each node thread and its sibling were, and how much of that was other users' work.

The system's nodes charge the device's memory time themselves, so they need no bandwidth cap. (A resctrl cap would not hold anyway for nodes of split layers, which read in bursts of a few milliseconds: [results/emulator-checks.md](results/emulator-checks.md#bursts-burst).)

## Checks

- `experiments.run`: the tokens, bit for bit, against the same split in one process.
- `experiments.llama.model_check`: the model on one node against llama.cpp's tokens and saved tensors, layer by layer, with the weights mapped and as a node loads them; `--split` also with split layers in one process; `--long` with long prompts.
- `ctest` in `build/`: `protocol-tests` (the protocol's rules), `runtime-tests` (the runtime's parts that need no model), `model-tests` (the model's parts that need no model file) and the simulator's scenarios ([simulation/scenarios.md](simulation/scenarios.md)).

## Predictions

`survival-odds` computes, for N nodes each storing the shards of its home's block (at most c of the S shards: `block_layout`), the exact probability that the requests still finish when k of the N nodes, drawn at random, are killed at once: that every shard still has a node that stores it, and that the nodes left can take a shard each. It sums over how many nodes of each block are killed rather than drawing kill sets, so the probability is exact; `--check` sets it against an exhaustive count and against draws, and `--broken`, odds that take every block as c homes, must fail it ([results/surviving-kills.md](results/surviving-kills.md)).

```bash
build/survival-odds                          # the tables: the probability at fractions killed, the most that may be killed for 99% (90%)
build/survival-odds --odds 641 5 160 320     # the probability with 160 and 320 of 641 nodes killed, each storing 5 shards
build/survival-odds --most 1601 5 0.99 0.9   # the most nodes that may be killed for the requests to finish with probability 99%, 90%
build/survival-odds --draw 641 5 320 1 --want infeasible  # a kill set for a run (JSON): 320 of 641, one not survived
```

`--stages` and `--P` give the layout (20 and 16 by default: S = 320).

## Figures

`docker exec oldnet uv run --group plots -m experiments.figures [NAME...]` draws `docs/figures/`: the diagrams of the system, the emulator's checks from their newest runs under `runs/emulator/`, llama.cpp's RPC baseline from `runs/baseline/`, and the odds of surviving from `survival-odds`. All are drawn in one style (`experiments/figures/style.py`), and every figure names the runs or the program it comes from in its footer.
