# swarm

Run one LLM split across many small, slow machines on a network, and see where the time goes. The machines are emulated on a single host: every node is a network namespace and a cgroup, resctrl caps each node's memory bandwidth and L3, links are shaped with tc netem, and a time dilation keeps compute and communication in the ratio they have on the real machines. CPU and memory only, no GPU.

![emulator architecture](docs/figures/arch.svg)

- [docs/emulator.md](docs/emulator.md): how the emulator works, its configuration, and what it cannot emulate.
- [docs/emulator-results.md](docs/emulator-results.md): how faithful the emulation is (CPU share, scheduling pauses, memory bandwidth, L3, network, time dilation).
- [docs/baseline-results.md](docs/baseline-results.md): llama.cpp RPC over 8 and 15 nodes, the baseline.
- [docs/engine.md](docs/engine.md): swarm's own engine: its code, pipelines, the output head on nodes of its own, split layers, nodes padded to a Raspberry Pi's CPU, and how runs are measured.
- [docs/engine-results.md](docs/engine-results.md): what the engine measures: correctness, where a token's time goes, several requests, long context, split layers, Raspberry Pi 5 and 4 nodes.
- [docs/performance-model.md](docs/performance-model.md): a model of decoding speed fitted on the engine, and the bounds it gives for layouts not built yet.

## Layout

```
sim/       the emulator: __main__.py (its command line), topo.py (configs), cpus.py, devices.py (the machines
           nodes stand for), netns.py, netem.py, cgroup.py, rdt.py, launch.py + launch.c (running programs in
           nodes), harness.py (running experiments on it)
bench/     the emulator's checks (python -m bench), the network at scale (scale.py), the llama.cpp RPC
           baseline (llama_rpc.py); probes/: the small programs they run in the nodes
engine/    swarm's engine on ggml: swarm-node, swarm-client (src/), plan.py, run.py, check.py, analyze.py
configs/   experiment configs (star8.toml, tree32.toml)
docs/      documentation and figures
Dockerfile the swarm container's image
runs/      not tracked: sim/ (what the emulator has up), engine/, emulator/ (stage0/ before 12-08), baseline/ (raw output of runs),
           ref/ (llama.cpp's reference outputs), worktrees/ (older commits checked out to measure again)
```

## Setup

Everything runs inside the `swarm` container, never on the host. The host is shared and has no passwordless sudo; the account is in the `docker` group. KVM, tun and vhost-net come in as devices; namespaces, qdiscs and the container's own cgroups need `NET_ADMIN`, `SYS_ADMIN` and no AppArmor profile (`ip netns` and remounting cgroupfs use mount). No `--privileged`.

```bash
S=$PWD
docker build -t swarm:26.04 - < $S/Dockerfile
docker volume create swarm-ccache
docker run -d --name swarm --init --cpuset-cpus 0-7,32-39 --memory 64g --memory-swap 64g --shm-size 16g \
  --pids-limit 100000 --device /dev/kvm --device /dev/net/tun --device /dev/vhost-net \
  --group-add $(getent group kvm | cut -d: -f3) \
  --cap-add NET_ADMIN --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
  -v $S:$S -v swarm-ccache:/ccache -w $S swarm:26.04 sleep infinity
docker exec -u root swarm chown ubuntu /ccache
docker exec swarm uv sync
```

- CPUs are a fixed set (`--cpuset-cpus`), not a time quota (`--cpus`): when a quota runs out the whole container stops until the next period, freezing every node at once. The normal set is CCD 0 (8 cores, 16 threads). For larger runs widen it without recreating the container, e.g. `docker update --cpuset-cpus 0-63 --memory 256g --memory-swap 256g swarm`, and narrow it again afterwards.
- Node setup (namespaces, cgroups, qdiscs) runs as root in the container (`docker exec -u root swarm ...`); builds and everything else run as the default `ubuntu` user (uid 1000, like the host user).
- Inside the container, kill only processes you started; never signal PID 1 (`docker-init`), or the container exits.
- The repository is mounted at the same path as on the host.
- Python: uv with the container's Python 3.14 (`pyproject.toml`, `uv.lock`). `sim`, `bench` and `engine` are packages, run from the repository's root as `uv run -m <package>[.<module>]`. Orchestration uses the standard library only; the `plots` dependency group (matplotlib) draws the figures in docs/figures/; `uv run --group lint ruff check` must pass. The image sets `PYTHONDONTWRITEBYTECODE`, so what runs as root leaves no root-owned bytecode in the tree.

## Use

```bash
docker exec -u root swarm uv run -m sim cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root swarm uv run -m sim check configs/tree32.toml
docker exec -u root swarm uv run -m sim up configs/tree32.toml
docker exec -u root swarm uv run -m sim exec 3 -- ping -c 3 10.1.0.1
docker exec -u root swarm uv run -m sim exec all --print -- hostname -I
docker exec -u root swarm uv run -m sim down
```

Validation:

```bash
docker exec -u root swarm uv run -m bench all          # the emulator's checks; nothing may be up
docker exec swarm uv run -m engine.check                                             # engine = llama.cpp, bit for bit
docker exec -u root swarm uv run -m engine.run --nodes 8 --check                     # engine on 8 emulated nodes
docker exec swarm uv run -m engine.check --long                                      # also prompts of 1.9K-13K tokens (slow)
docker exec -u root swarm uv run -m engine.run --nodes 15 --prompts long --check     # ... on 15 emulated nodes
docker exec swarm uv run -m engine.check --split                                     # split layers in one process
docker exec -u root swarm uv run -m engine.run --nodes 8 --split-layers 8 --check    # one group of 8 emulated nodes
docker exec swarm uv run -m engine.analyze runs/engine/<run>                         # where a token's time goes
```
