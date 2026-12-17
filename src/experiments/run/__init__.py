"""A run of real node processes (runtime/), checked against one process.

  docker exec oldnet uv run -m experiments.run --stages 2 --P 2 --replicas 2 --prompt p0 --prompt long0:150 --n-gen 32
  docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 14 --P 16 --nodes 240
  docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # the summary again, nothing run

Writes the plan (runtime/run_plan.h) to runs/runtime/<stamp>-<name>/, starts the N = replicas * G * P + 1
nodes (compute-node, each logging to node<i>.log through a pipe the run writes, its storage in n<i>/; the one more
takes a request's client role: protocol/succession.h), waits until every node says it is ready, then starts one
requester (requester) per prompt, all at once. Faults are given in seconds after the requesters start, of a node I or
a set of them (0-3,7, as the simulation's):
  kill:I@T      node I killed (SIGKILL)
  restart:I@T   node I started again: its storage is kept (a new incarnation, memory empty)
  stop:I@T1-T2  node I stopped (SIGSTOP) from T1, continued (SIGCONT) at T2
When the requesters end, every node is asked for its counts (SIGUSR1; the run waits until each has written
them, and names those that did not) and killed. A run passes when every request got the tokens of the
same model split over P ranks of one process (model-check --gen: every layer split as the nodes split it,
the prompt cut into the same steps, each rank with a node's threads, runs/ref/runtime/, made again for another
model-check binary, as a split layer's arithmetic is its; each request's in the run's reference<k>.txt), no node logged
WRONG, none ended by itself, and every node kept to the budget's chunks in flight (budget.txt: its budget line
says them, and stage 0 began no chunk of a prompt more steps ahead of the last stage than that). --node-mem MIB
is a node's memory for its budget (on the host too); fits:K the least with which K chunks in flight fit the
plan's heaviest node. --division F1,.. divides the layers so (stages 1 to G - 1's first layers; the plan's
division line), not as the budget does, to compare. A plan whose sockets ask more than the device's limits
(net.core.rmem_max, wmem_max: src/emulator/devices.py; the host's own on the host) is refused too. A rank's
thread count is part of the bits: ggml's attention for one token over 512 positions or more splits the work
by threads, and adds the threads' parts in an order that depends on how many there are. With --stops the faults leave
a shard no node can serve (analysis.survival_odds --draw ... --want infeasible): the run passes when every
request ends at the requesters' --timeout with fewer tokens than asked for, each of them the reference's. What the
requests' clients did (recomputations, shards assigned, take-overs) is read from the nodes' logs.

Where the processes run: on this host as they are (every node at this host's address), or with
--emulate DEVICE on the emulator (src/emulator/, docs/emulator.md; needs root): every node and requester in a
network namespace and cgroup of its own with the device's memory (--node-mem), on one switch (or as
--topology puts them: placement.domains_of()) with the
device's link (100 Mbit for duo256m; --loss), its CPU, memory and storage charged as the device's (the
plan's pad, cache_kib, storage_mbs, storage_ms, socket_max and link_mbit lines, from src/emulator/devices.py), the
hardware threads of --cpus shared in turn (placement.py): no bandwidth cap (the padding charges the
device's memory), a burner on each thread, a stage's nodes spread evenly over the threads (place()), no rows
more than needed; --cpus by default one thread of each core of CCD 0-2 but core 0 (of the container's
CPUs), both threads of a core if given (the device's time charged by calibrated costs, a busy core only makes
steps end late). Checked before the nodes start; network.json says which process runs
in which of the emulator's nodes. Emulated, the run itself (its polling, MemoryWatch) is pinned to the container's CPUs
off the nodes' cores.
At most 32 node processes on this host without the owner's approval; at most 644 processes emulated,
nodes and requesters (the owner approved 512 nodes on 2026-12-11, 640 on 2026-12-15, and up to 4 requesters, then
clients).
--emulate takes a device (duo256m), or host (the network only). --dilation D runs the system D times slower than its
devices, every process on the device's clock and the links D times slower (docs/emulator.md, Time dilation): every
time given and reported is the device's.
The run cleans up after itself however it ends: Ctrl-C, SIGTERM, SIGHUP (emulator.harness.end_on), and
none of them cuts short the emulator's bring-up or teardown or the processes' stopping.

Measured besides the tokens (summary.txt; mem.tsv, counts.tsv): each node's memory from when every
node is ready (its process's peak resident memory, reset then; emulated, its cgroup's anonymous and
socket memory too, and whether it was killed for memory), what it sent and how it pulled values
(its counts lines), each shard fetched and loaded and how long it took, and, emulated, the CPU others
used on the run's threads meanwhile, per thread. Everything the run prints is in run.log too, and
summary.txt holds the run's own lines (the CPUs, the placement, the faults as they came) before the
report. seen.json keeps what the run saw that its files do not (how processes ended, the memory's
peaks, the noise); --report RUN_DIR writes the report again from a run directory's files and
seen.json (summary-report.txt), without running anything.

Prompts: p0-p3 (experiments.model_check's PROMPTS, as tokenized for their llama.cpp references), long0:M (the
first M tokens of the first long one), or a file of token ids. --break-sum 1|2: every node adds the
partial sums of an all-reduce in the reverse order, or makes each sum one unit in the last place off (a broken
run, to check the check; the plan says so). --bin: the binaries to run (a batch copies them, so that
a build meanwhile does not change what it runs).

The modules: cli (the options, prompts, faults, the reference, the plan; main), placement (where the
processes run on the threads), procs (the processes: starting, signalling, stopping;
the run itself), measure (memory, the nodes' log lines), report (the summary).
"""
from experiments import ROOT

PROG = "experiments.run"
REF = ROOT / "runs" / "ref"
RUN_REF = REF / "runtime"
RUNS = ROOT / "runs" / "runtime"
BASE_PORT = 7100
REQUESTER_PORT_OFFSET = 4000    # requester k at BASE_PORT + this + k: after a node's port + 1000, 2000, 3000 (its shard
                                # server, its rows, its client endpoint: runtime/)
MAX_NODES = 32
MAX_EMULATED = 1124      # processes: nodes and requesters (the owner approved 1120 nodes, 12-17)
MIB = 1 << 20


def stage_of(i, stages, P):
    """the stage of node i's home shard (node i's is shard i mod S, S = stages * P)"""
    return (i % (stages * P)) // P
