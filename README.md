# swarm

Run one LLM split across many small, slow machines on a network, and see where the time goes. The machines are emulated on a single host: every node is a network namespace and a cgroup, resctrl caps each node's memory bandwidth and L3, links are shaped with tc netem, and a time dilation keeps compute and communication in the ratio they have on the real machines. CPU and memory only, no GPU.

![emulator architecture](docs/figures/arch.svg)

- [docs/emulator.md](docs/emulator.md): how the emulator works, its configuration, and what it cannot emulate.
- [docs/stage0-results.md](docs/stage0-results.md): how faithful the emulation is (CPU share, scheduling pauses, memory bandwidth, L3, network, time dilation).
- [docs/baseline-results.md](docs/baseline-results.md): llama.cpp RPC over 8 and 15 nodes, the baseline.
- [docs/engine-results.md](docs/engine-results.md): swarm's own engine, a pipeline with direct hops: correctness, where a token's time goes, several requests, long context, split layers, nodes with a Raspberry Pi 5's CPU.
- [docs/performance-model.md](docs/performance-model.md): a model of decoding speed fitted on the engine, and the bounds it gives for layouts not built yet.

## Layout

```
sim/       the emulator: swarm (CLI), topo.py, cpus.py, netns.py, shape_netem.py, cgroup.py, run.py, launch.c
bench/     microbenchmarks (vb_*.c), harness.py (running experiments), stage0.py (validation runs), baseline_rpc.py (llama.cpp RPC)
engine/    swarm's engine on ggml: swarm-node, swarm-client (src/), check.py, plan.py, run.py, analyze.py
configs/   experiment configs (star8.toml, tree32.toml)
docs/      documentation and figures
Dockerfile the swarm container's image
runs/      run state and raw output (not tracked)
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
- Python: uv with the container's Python 3.14 (`pyproject.toml`, `uv.lock`). Orchestration uses the standard library only; the `plots` dependency group (matplotlib) draws the figures in docs/figures/.

## Use

```bash
docker exec -u root swarm uv run sim/swarm cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root swarm uv run sim/swarm check configs/tree32.toml
docker exec -u root swarm uv run sim/swarm up configs/tree32.toml
docker exec -u root swarm uv run sim/swarm exec 3 -- ping -c 3 10.1.0.1
docker exec -u root swarm uv run sim/swarm exec all --print -- hostname -I
docker exec -u root swarm uv run sim/swarm down
```

Validation:

```bash
docker exec -u root swarm uv run bench/stage0.py cgroup calib burst v1 v2 v3 v4 v5 dilation   # nothing may be up
docker exec swarm uv run engine/check.py                                              # engine = llama.cpp, bit for bit
docker exec -u root swarm uv run engine/run.py --nodes 8 --check                      # engine on 8 emulated nodes
docker exec swarm uv run engine/check.py --long                                       # also prompts of 1.9K-13K tokens (slow)
docker exec -u root swarm uv run engine/run.py --nodes 15 --prompts long --check      # ... on 15 emulated nodes
docker exec swarm uv run engine/check.py --split                                      # split layers in one process
docker exec -u root swarm uv run engine/run.py --nodes 8 --split-layers 8 --check     # one group of 8 emulated nodes
```
