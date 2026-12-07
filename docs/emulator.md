# The emulator

How swarm emulates a network of small machines on one host, how a config describes one, and what the emulation cannot do. Measurements behind the choices here are in [stage0-results.md](stage0-results.md).

## Nodes

A node is a set of processes that share:

- a network namespace `swn<i>` with one interface, `eth0`;
- a cgroup `/swarm/swn<i>` under the container's own cgroup, with `cpuset.cpus`, `memory.max`, `memory.swap.max 0` and `pids.max 4096`;
- an EEVDF scheduler slice, set with `sched_setattr` before the program starts.

`sim/launch.c` enters all three and execs the program, so its children inherit them; `swarm exec` and the benchmark driver run everything through it.

All nodes share the host's clock: `CLOCK_MONOTONIC` readings from different nodes compare directly, so timing across nodes needs no clock sync.

## Network

![tree32 topology](figures/tree32.svg)

- Every node's veth pair connects `eth0` to a Linux bridge. A `star` topology has one bridge (`swcore`). A `tree` has a bridge per group (`swg<g>`), each joined to `swcore` by an uplink veth pair (`swg<g>u`, `swg<g>c`).
- Addresses run in node order from 10.1.0.1 in one /16. MAC addresses derive from the IP address, and every node's neighbour table is written at bring-up, so there is no ARP and no IPv6 link-local chatter.
- Shaping: one netem qdisc on each end of every veth, so each direction of a link gets its rate, delay, jitter and loss once. A packet between two nodes in a group crosses two access links; between groups it also crosses two uplinks.
- Bring-up feeds `ip -batch` and `tc -batch`; 32 nodes come up in about 0.15 s.

## CPU

- `share` mode (default): each node is pinned with `cpuset.cpus`. With less than one CPU per node, 1/k of a CPU, k nodes share one logical CPU and the scheduler splits it between them. With n CPUs per node, a node gets n logical CPUs to itself.
- `quota` mode: every node may run on all the experiment's CPUs, and `cpu.max` caps it. The period is at least 1 ms / share, since cgroup v2 quotas are at least 1 ms. It is less accurate than `share` and lets nodes migrate.
- Placement: `ccd` and `pack` put both threads of a core next to each other, core after core; `spread` uses the first thread of every core before any second thread. A node on a busy SMT sibling has about 57% of a free core's compute.
- Slice: 0.3 ms by default. The host kernel has HZ=1000 and HRTICK off, so busy nodes on one CPU take turns of whole ticks: a 0.3 ms slice gives 1 ms turns, the kernel default (2.8 ms) gives 3 ms. `slice = "default"` keeps the kernel's.

## Memory

- `memory.max` per node from the profile, no swap. A node over its limit is OOM-killed, and no other node is.
- No `memory.high`. Without swap a task over `memory.high` cannot reclaim its anonymous memory: it stays throttled in `mem_cgroup_handle_over_high` and never reaches `memory.max`. A swapless small machine gets OOM-killed instead.

## Time dilation

Memory bandwidth cannot be limited per node, and the nodes share it: at two nodes per hardware thread a node gets about 1.7 GB/s, a Raspberry Pi 5 about 10 GB/s. LLM decode is bound by memory bandwidth, so the nodes compute about 6x slower than the machines they stand for, while the links would run at real speed.

`[emulation] dilation = f` slows the links instead: delays and jitter × f, rates ÷ f. The whole system then runs f times slower than the machines it emulates, and every measured duration ÷ f is emulated time. `state.json` records `dilation` for the programs that need it.

- f comes from `bench/stage0.py calib`: all nodes of a config stream memory at once, and f = the profile's `mem_bw` ÷ the bandwidth a node gets. For `configs/tree32.toml` that is 10 ÷ 1.76 = 5.7.
- The host does f times fewer packets per wall second for the same emulated load, so the network emulation's own CPU cost and its latency tail shrink by f in emulated time.
- Dilation matches the bandwidth-bound part of the work. Compute-bound work (prefill) runs faster than on the real machines in emulated time.
- f = 1 treats a node as a machine with the bandwidth it measures here.

## Configuration

A TOML file per experiment. `sim/swarm check <config>` validates one against the container's CPUs and memory without changing anything.

```toml
name = "tree32"

[nodes]
count = 32
profile = "pi5"            # pi4, pi5, laptop, or one defined under [profiles]
placement = "ccd"          # ccd, pack, spread
cpus = "0-7,32-39"         # optional; default: the container's cpuset

[profiles]                 # optional extra profiles
mine = { cpu = 0.25, memory = "512M", mem_bw = 4 }

[network]
impl = "netem"
topology = "tree"          # star, tree
group_size = 8             # tree only; must divide count
access = { rate = "1gbit", delay = "0.2ms", jitter = "0ms", loss = "0%" }
uplink = { rate = "10gbit", delay = "0.3ms" }

[cpu]
mode = "share"             # share, quota
slice = "0.3ms"            # default 0.3ms; "default" keeps the kernel's
period = "10ms"            # quota mode only

[emulation]
dilation = 5.7             # default 1
```

Built-in profiles (`cpu` is the share of one logical CPU, `mem_bw` the bandwidth of the machine it stands for, in GB/s):

- `pi4`: cpu 0.25, memory 1G, mem_bw 4
- `pi5`: cpu 0.5, memory 1G, mem_bw 10
- `laptop`: cpu 1, memory 2G, mem_bw 20

`check` and `up` refuse a config whose nodes need more CPUs or memory than the container has, or CPUs outside its cpuset.

## Commands

- `swarm cginit --test 30`: once per container. Remounts the container's cgroupfs read-write, moves its processes into `/init` and delegates cpu, cpuset, memory and pids to `/swarm`. With `--test`, the change is undone unless a new `docker exec` still works within 30 s.
- `swarm up <config>`: namespaces, bridges, shaping, cgroups. State goes to `runs/<name>/state.json`, addresses to `runs/<name>/hosts.tsv` (id, namespace, address, group, CPUs).
- `swarm exec <all|id|swnN|a-b> [--print] -- <command>`: runs a command in nodes through `launch`; several nodes run in parallel, their output goes to `runs/<name>/exec/<time>/`.
- `swarm status`, `swarm down`: down kills what runs in the nodes and removes everything by name, even without the state file.

## What it cannot emulate

- Memory bandwidth and L3 per node: they are shared (one CCD tops out near 55 GB/s and has one 32 MB L3) and need host root to partition. Time dilation compensates for bandwidth; working sets that fit in L3 together run 3-6x faster than bandwidth-bound ones.
- Isolation from the rest of the host: other users' processes are not pinned and run on the experiment's CPUs too, 4-15% of the time on average in the runs so far. `bench/stage0.py` records this for every run and flags runs above 10%.
- Network processing cost: most softirq time is not charged to the node cgroups, so a node's packet processing partly comes free, unlike on a real machine.
