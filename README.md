# swarm

A 35B model on a crowd of devices each too small to hold more than a sliver of it, that cannot be shut down. Qwen4-35B-A3B is split into shares of a few hundred MiB, each held by a couple of nodes and stored on a few more; nodes may die, stop, come back or be cut off with their switch, and the model goes on answering, every token the same as on one machine. Two parts, in order, on Milk-V Duo 256M nodes:

1. The fewest nodes that can hold the model (224) are already the fastest for one stream: more nodes add no speed, measured against one machine holding the whole model.
2. So the nodes beyond them go to surviving: with the model in its 224 shares, how large a fraction of 256 to 1024 nodes can be killed at once and it still answers.

The repository is three things: the system (`model/` and `swarm/`, C++), the emulator it runs on (`sim/`, Python), and the experiments on it (`lab/`, Python). The devices are emulated on a single host: every node is a network namespace and a cgroup, resctrl caps each node's memory bandwidth and L3, links are shaped with tc netem, and a time dilation keeps compute and communication in the ratio they have on the real machines. CPU and memory only, no GPU.

![emulator architecture](docs/figures/arch.svg)

The system:
- [docs/system.md](docs/system.md): the whole: roles, seats, a token's way, the two parts of the code and a map of it.
- [docs/compute.md](docs/compute.md): computing the model over the nodes: pipelines, the output head on nodes of its own, long context, split layers, nodes padded to a device's CPU.
- [docs/survival.md](docs/survival.md): surviving faults: seats with copies and stored shares, a voted view, detection and recovery, the epoch, the watchdog, repairs.

The emulator and the experiments:
- [docs/emulator.md](docs/emulator.md): how the emulator works, its configuration, and what it cannot emulate.
- [docs/lab.md](docs/lab.md): runs, checks, fault scenarios, the regression runs, measuring, figures.

Results:
- [docs/results/emulator.md](docs/results/emulator.md): how faithful the emulator is (CPU share, scheduling pauses, memory bandwidth, L3, network, time dilation).
- [docs/results/baseline.md](docs/results/baseline.md): llama.cpp RPC over 8 and 15 nodes, the baseline.
- [docs/results/fewest-nodes.md](docs/results/fewest-nodes.md): the first part: 224 to 640 emulated Milk-V Duo 256M nodes against one holding the whole model.
- [docs/results/speed.md](docs/results/speed.md): correctness, where a token's time goes, several requests, long context, split layers, Raspberry Pi 5 and 4 nodes.
- [docs/results/survival.md](docs/results/survival.md): what swarm does under faults.
- [docs/results/duo-scale.md](docs/results/duo-scale.md): the protocol core's runtime on 240 emulated Duo 256M processes: segments, conversations at once, recomputing, copies, saves, waits, and the settings they decide.
- [docs/results/performance-model.md](docs/results/performance-model.md): a model of decoding speed fitted on the runs, and the bounds it gives for layouts not built yet.

## Layout

```
CMakeLists.txt  builds all the C++ into build/
model/          C++: the model on one node, on ggml (a node's share, one step); knows nothing of networks
  check/        swarm-check (the model against llama.cpp), dump-ref (llama.cpp's reference outputs)
swarm/          C++: the distributed system, using model/ only through Model, State, Runner, Exchange
  net/          the protocol, transport, the trace
  control/      the view, voting, detection and recovery, repairs
  node/         a node: the main loop, sequences and steps, syncs, the owner; swarm-node
  client/       swarm-client
sim/            the emulator: nodes, topologies, devices, resctrl, netem, running programs in nodes, the
                faults it can make (faults.py); validate/: how faithful it is, and the probes it runs
lab/            the experiments: layouts, runs, fault scenarios, checks, analysis, regression runs, the
                llama.cpp baseline, the performance model, figures
configs/        topologies/: emulator configs; scenarios/: the tests (a run and its faults), by group
docs/           documentation; results/; figures/
Dockerfile      the swarm container's image
runs/           not tracked: sim/ (what the emulator has up), engine/ (swarm's runs), emulator/ (stage0/ before
                12-08), baseline/, ref/ (llama.cpp's reference outputs), worktrees/ (older commits)
```

## Setup

Everything runs inside the `swarm` container, never on the host. The host is shared and has no passwordless sudo; the account is in the `docker` group. KVM, tun and vhost-net come in as devices; namespaces, qdiscs and the container's own cgroups need `NET_ADMIN`, `SYS_ADMIN` and no AppArmor profile (`ip netns` and remounting cgroupfs use mount). No `--privileged`.

```bash
S=$PWD
docker build -t swarm:26.04 - < $S/Dockerfile
docker volume create swarm-ccache
docker run -d --name swarm --init --cpuset-cpus 0-7,32-39 --memory 128g --memory-swap 128g --shm-size 16g \
  --pids-limit 100000 --device /dev/kvm --device /dev/net/tun --device /dev/vhost-net \
  --group-add $(getent group kvm | cut -d: -f3) \
  --cap-add NET_ADMIN --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
  -v $S:$S -v swarm-ccache:/ccache -w $S swarm:26.04 sleep infinity
docker exec -u root swarm chown ubuntu /ccache
docker exec swarm uv sync
# after every start of the container: the model's files on a RAM disk (32 GiB), which runs read from
docker exec -u root swarm sh -c 'mkdir -p /models-ram && mount -t tmpfs -o size=33g tmpfs /models-ram && chown ubuntu /models-ram'
docker exec swarm sh -c 'cp -L models/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf /models-ram/'
```

- The RAM disk: a node loads its share from the model's files, and the host's disk is shared: when others use it, a load that takes seconds can take minutes. `lab` reads the model from `/models-ram` when it is there, else from `models/`.
- CPUs are a fixed set (`--cpuset-cpus`), not a time quota (`--cpus`): when a quota runs out the whole container stops until the next period, freezing every node at once. The normal set is CCD 0 (8 cores, 16 threads); the regression runs use CCD 0 and 1 (`docker update --cpuset-cpus 0-15,32-47 swarm`). Memory: the largest regression runs hold three copies of the model (about 60 GiB) besides the RAM disk. For larger runs widen it without recreating the container, e.g. `docker update --cpuset-cpus 0-63 --memory 256g --memory-swap 256g swarm`, and narrow it again afterwards.
- Node setup (namespaces, cgroups, qdiscs) runs as root in the container (`docker exec -u root swarm ...`); builds and everything else run as the default `ubuntu` user (uid 1000, like the host user).
- Inside the container, kill only processes you started; never signal PID 1 (`docker-init`), or the container exits.
- The repository is mounted at the same path as on the host.
- Python: uv with the container's Python 3.14 (`pyproject.toml`, `uv.lock`). `sim` and `lab` are packages, run from the repository's root as `uv run -m <package>[.<module>]`. Orchestration uses the standard library only; the `plots` dependency group (matplotlib) draws the figures in docs/figures/; `uv run --group lint ruff check` must pass. The image sets `PYTHONDONTWRITEBYTECODE`, so what runs as root leaves no root-owned bytecode in the tree.

## Use

```bash
docker exec -u root swarm uv run -m sim cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root swarm uv run -m sim check configs/topologies/tree32.toml
docker exec -u root swarm uv run -m sim up configs/topologies/tree32.toml
docker exec -u root swarm uv run -m sim exec 3 -- ping -c 3 10.1.0.1
docker exec -u root swarm uv run -m sim exec all --print -- hostname -I
docker exec -u root swarm uv run -m sim down
```

Validation:

```bash
docker exec -u root swarm uv run -m sim.validate all   # the emulator's checks; nothing may be up
docker exec swarm uv run -m lab.check                  # builds the C++; the model = llama.cpp, bit for bit
docker exec swarm uv run -m lab.check --split          # ... split layers in one process
docker exec swarm uv run -m lab.check --long           # ... prompts of 1.9K-13K tokens too (slow)
docker exec swarm uv run -m lab.suite                  # regression: no faults, 14 fault scenarios, faults at random
docker exec -u root swarm uv run -m lab.suite net      # ... network faults on 32 emulated nodes
```

Runs (docs/lab.md):

```bash
docker exec swarm uv run -m lab.run --local 8 --split-layers 2 --copies 2 --check --fault "at 2 kill 1"
docker exec -u root swarm uv run -m lab.run --nodes 8 --check                     # a pipeline on 8 emulated nodes
docker exec -u root swarm uv run -m lab.run --nodes 8 --split-layers 8 --check    # one group of 8
docker exec -u root swarm uv run -m lab.run --nodes 15 --prompts long --check     # long prompts on 15
docker exec swarm uv run -m lab.analyze runs/engine/<run>                         # where a token's time goes
```
