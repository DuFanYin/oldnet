# OldNet

A 35B model on a crowd of small compute nodes, each too small to hold more than a sliver of it, that cannot be shut down. Qwen4-35B-A3B is split into shards of a few hundred MiB, each held by a couple of nodes and stored on a few more; nodes may die, stop, come back or be cut off with their switch, and the model goes on answering, every token the same as on one machine. Two parts, in order, on compute nodes each equivalent to a Milk-V Duo 256M (200 MiB of memory, 0.4 GB/s of memory bandwidth, one core 22.4 times slower than a host thread, a 100 Mbit link, storage read at 20 MB/s):

1. One stream as fast as it goes: 224 nodes, 14 stages of 16, measured against one machine holding the whole model. A stage's nodes split its layers, at most 16 ways (the attention's 16 heads), each node reading its share; a token goes through the stages one after another, and a stage costs about nothing besides its layers, while a prompt's chunks go through them as a pipeline, at its slowest stage's pace. Fewer stages of 16 have stages of four layers, whose nodes hold fewer chunks in flight than there are stages: they decode as fast and take a prompt slower. More stages decode and take a prompt no faster, as stage 0 (the token embeddings and the PLE layer) is already the slowest at 14 ([why 224](docs/results/fewest-nodes.md#why-224)).
2. So the nodes beyond them go to surviving: with the model in its 224 shards, how large a fraction of 256 to 1120 nodes (224 x 5) can be killed at once and it still answers.

The repository is three things: the system (`model/`, `protocol/`, `runtime/`, `simulator/`, C++), the emulator it runs on (`src/emulator/`, Python), and the experiments on it (`src/experiments/`, `src/analysis/`, Python). The compute nodes are emulated on a single host: every node is a network namespace and a cgroup, resctrl caps each node's memory bandwidth and L3, links are shaped with tc netem, a node pads its CPU work to the device's, and a time dilation keeps compute and communication in the ratio they have on the real machines. CPU and memory only, no GPU.

![emulator architecture](docs/figures/arch.svg)

The system:
- [docs/system.md](docs/system.md): the whole: roles, shards, a token's way, the parts of the code and a map of it.
- [docs/compute.md](docs/compute.md): computing the model over the nodes: stages, split layers, several requests on a node, the output head, long context, nodes padded to a device's CPU.
- [docs/protocol.md](docs/protocol.md): surviving faults: values by name, records, the client's two decisions (assign, recompute), checkpoints, the whole state from a node of the same shard, asking through a third node, the settings.
- [docs/simulation.md](docs/simulation.md): the protocol of a whole run in one process: one run, its faults and checks, the scenarios, runs with faults drawn from the seed.

The emulator and the experiments:
- [docs/emulator.md](docs/emulator.md): how the emulator works, its configuration, and what it cannot emulate.
- [docs/experiments.md](docs/experiments.md): runs of the runtime, what a run measures, the checks, the figures.

Results:
- [docs/results/emulator-checks.md](docs/results/emulator-checks.md): how faithful the emulator is (CPU share, scheduling pauses, memory bandwidth, L3, network, time dilation).
- [docs/results/baseline.md](docs/results/baseline.md): llama.cpp RPC over 8 and 15 nodes, the baseline.
- [docs/results/fewest-nodes.md](docs/results/fewest-nodes.md): the first part: 224 to 640 compute nodes, each equivalent to a Milk-V Duo 256M, against one holding the whole model.
- [docs/results/speed.md](docs/results/speed.md): the first phase's runtime: correctness, where a token's time goes, several requests, long context, split layers, nodes equivalent to a Raspberry Pi 5 or 4.
- [docs/results/runtime-240-nodes.md](docs/results/runtime-240-nodes.md): the runtime on 240 compute nodes, each equivalent to a Milk-V Duo 256M: a prompt's chunks, requests at once, recomputing, fetching shards, checkpoints, waits, rule L, and the settings they decide.
- [docs/results/surviving-kills.md](docs/results/surviving-kills.md): many nodes killed at once: the exact odds that the requests can still be completed, the protocol in the simulation (256 to 1024 nodes), and the runtime on 256, 448 and 512 compute nodes, each equivalent to a Milk-V Duo 256M.
- [docs/results/performance-model.md](docs/results/performance-model.md): a model of decoding speed fitted on the first phase's runs, and the bounds it gives for layouts not built yet.

## Layout

```
CMakeLists.txt  builds all the C++ into build/
base/           C++: fatal errors, formatted strings, clocks (headers only, for every part)
model/          C++: the model on one node, on ggml (a node's shard, one step); knows nothing of networks
protocol/       C++: every rule of the distributed system, a node's and a request's client's; no I/O, no model
runtime/        C++: compute-node and client: the protocol in real processes, on the model and a real network
simulator/      C++: simulate: the protocol of a whole run in one process, a made-up network and compute
tools/          C++: model-check (the model against llama.cpp), dump-ref (llama.cpp's reference outputs),
                pad-bench (one shard's steps, padded), model-info (the model's tensors and costs, a node's
                memory by the budget)
tests/          protocol-tests, runtime-tests, model-tests (C++); the Python's unit tests; check.sh, the whole
                check of a change, and sim_outputs.sh, the simulation's outputs it compares
src/            the Python, three packages (uv run -m <package>):
  emulator/     the emulator: nodes, topologies (topologies/), devices, resctrl, netem, running programs in
                nodes (launch.c, burn.c); validate/: how faithful it is, and the probes it runs
  experiments/  runs of the runtime, the model against llama.cpp, the llama.cpp baseline
  analysis/     layouts, the performance model, the odds of surviving, the first phase's analysis, figures
docs/           documentation; results/; figures/
Dockerfile      the container's image
runs/           not tracked: runtime/ (experiments.run's runs), emulator-up/ (what the emulator has up),
                emulator/ (the emulator's checks; stage0/ before 12-08), ref/ (llama.cpp's reference
                outputs), baseline/, engine/ (the first phase's runs), worktrees/ (older commits)
```

## Setup

Everything runs inside the `oldnet` container, never on the host. The host is shared and has no passwordless sudo; the account is in the `docker` group. KVM, tun and vhost-net come in as devices; namespaces, qdiscs and the container's own cgroups need `NET_ADMIN`, `SYS_ADMIN` and no AppArmor profile (`ip netns` and remounting cgroupfs use mount). No `--privileged`.

```bash
S=$PWD
docker build -t oldnet:26.04 - < $S/Dockerfile
docker volume create oldnet-ccache
docker run -d --name oldnet --init --cpuset-cpus 0-7,32-39 --memory 128g --memory-swap 128g --shm-size 16g \
  --pids-limit 100000 --device /dev/kvm --device /dev/net/tun --device /dev/vhost-net \
  --group-add $(getent group kvm | cut -d: -f3) \
  --cap-add NET_ADMIN --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
  -v $S:$S -v oldnet-ccache:/ccache -w $S oldnet:26.04 sleep infinity
docker exec -u root oldnet chown ubuntu /ccache
docker exec oldnet uv sync
docker exec oldnet sh -c 'cmake -S . -B build && cmake --build build -j16'   # the C++, and the emulator's C programs
# after every start of the container: the model's files on a RAM disk (32 GiB), which runs read from
docker exec -u root oldnet sh -c 'mkdir -p /models-ram && mount -t tmpfs -o size=33g tmpfs /models-ram && chown ubuntu /models-ram'
docker exec oldnet sh -c 'cp -L models/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf /models-ram/'
```

- The RAM disk: a node loads its shard from the model's files, and the host's disk is shared: when others use it, a load that takes seconds can take minutes. `experiments` reads the model from `/models-ram` when it is there, else from `models/`.
- CPUs are a fixed set (`--cpuset-cpus`), not a time quota (`--cpus`): when a quota runs out the whole container stops until the next period, freezing every node at once. The normal set is CCD 0 (8 cores, 16 threads); the emulated runs of 240 nodes use CCD 0-2 (`docker update --cpuset-cpus 0-23,32-55 oldnet`). For larger runs widen it without recreating the container, e.g. `docker update --cpuset-cpus 0-63 --memory 256g --memory-swap 256g oldnet`, and narrow it again afterwards.
- Node setup (namespaces, cgroups, qdiscs) runs as root in the container (`docker exec -u root oldnet ...`); builds and everything else run as the default `ubuntu` user (uid 1000, like the host user).
- Inside the container, kill only processes you started; never signal PID 1 (`docker-init`), or the container exits.
- The repository is mounted at the same path as on the host.
- Python: uv with the container's Python 3.14 (`pyproject.toml`, `uv.lock`). `emulator`, `experiments` and `analysis` are packages under `src/`, which `uv sync` installs editable into `.venv/`; run them from the repository's root as `uv run -m <package>[.<module>]`. The emulator's programs in C (`launch.c`, `burn.c` and the probes) are built by CMake with the rest, into `build/`. Orchestration uses the standard library only; the `plots` dependency group (matplotlib) draws the figures in docs/figures/; `uv run --group lint ruff check` must pass. The image sets `PYTHONDONTWRITEBYTECODE`, so what runs as root leaves no root-owned bytecode in the tree.

## Use

```bash
docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root oldnet uv run -m emulator check src/emulator/topologies/tree32.toml
docker exec -u root oldnet uv run -m emulator up src/emulator/topologies/tree32.toml
docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.1
docker exec -u root oldnet uv run -m emulator exec all --print -- hostname -I
docker exec -u root oldnet uv run -m emulator down
```

Checks:

```bash
docker exec -u root oldnet uv run -m emulator.validate all   # the emulator's checks; nothing may be up
docker exec oldnet uv run -m experiments.model_check         # builds the C++; the model = llama.cpp, bit for bit
docker exec oldnet uv run -m experiments.model_check --split # ... split layers in one process
docker exec oldnet uv run -m experiments.model_check --long  # ... prompts of 1.9K-13K tokens too (slow)
docker exec oldnet sh -c 'cd build && ctest'                 # the protocol's tests, the runtime's, the simulation's scenarios
docker exec oldnet ./build/simulate --random 100 --hard      # 100 runs with faults drawn from the seed
docker exec oldnet tests/check.sh NAME [BASE] [--model] [--local]  # all of a change's checks (runs/check/NAME/)
```

Runs ([docs/experiments.md](docs/experiments.md)):

```bash
docker exec oldnet uv run -m experiments.run --stages 2 --P 2 --replicas 2 --prompt p0 --prompt long0:150 --n-gen 32
docker exec oldnet uv run -m experiments.run --stages 2 --P 2 --replicas 2 --fault kill:1@2
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 14 --P 16 --nodes 240 --n-gen 32
```
