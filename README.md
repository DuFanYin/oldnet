# OldNet

OldNet runs a 35-billion-parameter language model, Qwen4-35B-A3B, on hundreds of tiny computers, none of which can hold more than a sliver of it. The computers can crash, pause, come back, or lose their network, and the model keeps answering. Every token it produces is exactly the same, bit for bit, as the token one big machine would produce.

Each computer, or **node**, has 200 MiB of memory, one slow CPU core (0.25 GHz), 0.5 GB/s of memory bandwidth, a link to a wide-area network (20 Mbit/s up, 100 down, 20 ms from any other node), and a microSD card for storage: about a Milk-V Duo 256M. The whole model is about a hundred times larger than one node's memory.

## The two questions

1. **How fast can one request go?** The model is cut into 320 shards: 20 stages of two consecutive layers, each split 16 ways. With five shards stored on each node, which surviving many failures takes, 20 × 16 is the fastest layout that fits a node's 200 MiB, at about 6.1 s a token on the wide-area network by its cost rule (`model-info --layouts`; [compute.md](docs/compute.md#the-budgets-of-four-layouts)). Its measured speed comes with the final measurements. On a rack's network (2 ms between nodes), 224 nodes, 14 stages of 16, generated a token in 1.73 s, 5.4 times as fast as a single such node with enough memory for the whole model ([why 224](docs/results/fewest-nodes.md#why-224)).
2. **How many nodes can fail?** Extra nodes therefore go to survival. Each shard is computed by a few nodes and stored on a few more: at 320k + 1 nodes, k copies of the model and the node that takes the client's role. The probability that the request still finishes when a fraction of the nodes is killed at once is computed exactly, as a curve. With five shards stored on each node: of 1601 nodes, three quarters killed at once, drawn at random, the request still finishes bit for bit with probability 95.6%, and with half of them killed it fails about once in 630,000 tries; 641 nodes need 321 of them, and with half killed (320, as many as can be) the request still finishes with probability 94.4%. For it to finish with probability 99%, at most 70.6% of 1601 nodes may be killed at random, and 42.0% of 641 ([surviving-kills.md](docs/results/surviving-kills.md), `survival-odds`). On the rack's network, with 512 nodes of 14 × 16 we killed 25%, 50% and 55% of them at once and the request still finished with every token right; so did 256 nodes with 10% killed and 448 with 25%.

## How it works

- **Sharding.** The model's layers are divided into stages, and each stage's layers are split across its shards. A token passes through the stages in turn; within a stage, the shards combine their partial results with all-reduces, always adding in the same order, so every node gets the same bits. Details: [compute.md](docs/compute.md).
- **Values by name.** Everything nodes exchange has a name that fixes its bits, so a missing value can be taken from anyone who has it. Nothing needs to be agreed on beyond the nodes' own records of what they hold.
- **Two decisions, one place.** The coordinator watches the nodes and makes the only two decisions: give a shard with no node a new node, and recompute the request when some shard has lost its KV cache. Checkpoints let a recomputation resume partway. The coordinator is a role one node takes on, and when that node fails another takes it over, so nothing outside the nodes has to survive. Details: [protocol.md](docs/protocol.md).
- **Mistakes cost time, never tokens.** A step only runs on exactly the KV cache that came before it, so a wrong guess about a failure can slow a request down but cannot change its answer.

## How it is tested

All of this runs on one large host, with no special hardware and no GPU.

- **The emulator** makes each node a real process in its own network namespace and memory-limited cgroup, connected by shaped network links. Each node charges itself the time the real device's CPU, memory and storage would take, so the timings are those of the device ([emulator.md](docs/emulator.md)).
- **The simulator** runs the same protocol code for a whole network inside one process, with a simulated network and a stand-in model, so thousands of failure scenarios run in minutes ([simulation/](docs/simulation/README.md)).
- **Exactness is checked everywhere.** The model is compared with llama.cpp tensor by tensor, and every run's tokens are compared with a reference computed in one place.

## Read more

The system:

- [system.md](docs/system.md): the big picture and a map of the code.
- [compute.md](docs/compute.md): how the nodes divide the model's computation, how memory is budgeted, and how a node behaves like a slower device.
- [protocol.md](docs/protocol.md): how nodes and coordinators keep requests going through failures.
- [embedding.md](docs/embedding.md): how another system gives the protocol its network, compute and storage.
- [models.md](docs/models.md): every model a number is predicted by: survival, a token's time, memory, the link, recovery.
- [simulation/](docs/simulation/README.md): the simulator, its scenarios, and its random failure runs.

The emulator and the experiments:

- [emulator.md](docs/emulator.md): how the emulator works, how to configure it, and what it cannot emulate.
- [experiments.md](docs/experiments.md): how runs are made, what they measure, and the checks.

Results:

- [fewest-nodes.md](docs/results/fewest-nodes.md): which layout was fastest for one request on a rack's network, and why 224 nodes.
- [surviving-kills.md](docs/results/surviving-kills.md): many nodes killed at once: the exact odds, the simulator, and 256 to 512 real nodes (on a rack's network, 224 shards).
- [runtime-240-nodes.md](docs/results/runtime-240-nodes.md): the system on 240 nodes: prompts, recomputing, fetching shards, checkpoints, and the settings they decided.
- [speed.md](docs/results/speed.md): the model against llama.cpp: the same numbers on one node, the same tokens with its layers split.
- [baseline.md](docs/results/baseline.md): llama.cpp's RPC backend on the same kind of cluster, for comparison.
- [emulator-checks.md](docs/results/emulator-checks.md): how faithful the emulator is.

## Layout

| path | what |
|---|---|
| `model/` | C++: the model on one node, on llama.cpp's ggml |
| `device/` | C++: the small computer a node stands for, and how a node is charged its time; `pad-bench` |
| `protocol/` | C++: every rule of the distributed system; no I/O, no clock, no model |
| `runtime/` | C++: the `compute-node` and `requester` programs, which run the protocol on the model and a real network |
| `simulator/` | C++: the `simulate` program, which runs a whole network in one process |
| `emulator/` | Python: the emulator, its network and devices, and its own checks (`validate/`) |
| `experiments/` | Python: runs of the system, the model against llama.cpp (with the C++ `model-check` and `dump-ref`), the llama.cpp baseline |
| `tests/` | the whole system's checks, and `check.sh`, which runs every check of a change; each part's unit tests are beside its code |
| `docs/` | the documentation, `results/` and `figures/` |
| `third_party/llama.cpp` | not tracked: llama.cpp at commit `dd3417b`, whose ggml the C++ builds on |
| `weights/` | not tracked: the model's GGUF files |
| `runs/` | not tracked: every run's output |

## Getting started

Everything runs inside a Docker container. The host needs Docker, KVM, and the `tun` and `vhost-net` devices. The container needs the `NET_ADMIN` and `SYS_ADMIN` capabilities and no AppArmor profile, since it creates network namespaces, traffic shapers and cgroups; it does not need `--privileged`.

```bash
S=$PWD    # the repository's root; the container mounts it at the same path
docker build -t oldnet:26.04 - < $S/Dockerfile
docker volume create oldnet-ccache
docker run -d --name oldnet --init --cpuset-cpus 0-7,32-39 --memory 128g --memory-swap 128g --shm-size 16g \
  --pids-limit 100000 --device /dev/kvm --device /dev/net/tun --device /dev/vhost-net \
  --group-add $(getent group kvm | cut -d: -f3) \
  --cap-add NET_ADMIN --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
  -v $S:$S -v oldnet-ccache:/ccache -w $S oldnet:26.04 sleep infinity
docker exec -u root oldnet chown ubuntu /ccache
docker exec oldnet uv sync

# llama.cpp, whose ggml the C++ builds on
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp && git -C third_party/llama.cpp checkout dd3417b
docker exec oldnet sh -c 'cd third_party/llama.cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_RPC=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF && cmake --build build -j16'

# the C++ and the emulator's C programs
docker exec oldnet sh -c 'cmake -S . -B build && cmake --build build -j16'

# the model: put the three GGUF files of Qwen4-35B-A3B Q4_K_M in weights/, then, after every start of the
# container, copy them to a RAM disk, which the runs read from
docker exec -u root oldnet sh -c 'mkdir -p /models-ram && mount -t tmpfs -o size=33g tmpfs /models-ram && chown ubuntu /models-ram'
docker exec oldnet sh -c 'cp -L weights/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf /models-ram/'
```

A few things worth knowing:

- **Give the container a fixed set of CPUs** (`--cpuset-cpus`), not a time quota (`--cpus`). When a quota runs out, the whole container stops until the next period, freezing every node at once. Eight cores with both hardware threads are enough for small runs; 240 emulated nodes used 24 cores. The set can be changed without recreating the container: `docker update --cpuset-cpus ... --memory ... oldnet`.
- **The RAM disk** keeps load times steady: every node loads its shard from the model's files, and a shared disk can turn seconds into minutes. The experiments read from `/models-ram` when it is there, otherwise from `weights/`.
- **Setting up nodes needs root** inside the container (`docker exec -u root oldnet ...`); building and everything else run as the default `ubuntu` user.
- **Never signal PID 1** inside the container (`docker-init`): the container would exit.
- **Python** runs with uv (`pyproject.toml`, `uv.lock`). `emulator` and `experiments` are packages at the repository's root; run them from there as `uv run -m <package>[.<module>]`. Figures need the `plots` group (`uv run --group plots ...`).

## Use

The emulator on its own:

```bash
docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root oldnet uv run -m emulator check    # the reference config; or check <config.toml>
docker exec -u root oldnet uv run -m emulator up
docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.1
docker exec -u root oldnet uv run -m emulator down
```

Runs of the system ([experiments.md](docs/experiments.md)):

```bash
docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --prompt p0 --prompt long0:150
docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --fault kill:1@2
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --shards-per-stage 16 --shards-per-node 5 --nodes 641 --n-gen 32
```

Checks:

```bash
docker exec -u root oldnet uv run -m emulator.validate all       # the emulator's own checks (nothing may be up)
docker exec oldnet uv run -m experiments.llama.model_check             # the model equals llama.cpp, bit for bit
docker exec oldnet uv run -m experiments.llama.model_check --split     # ... with split layers, in one process
docker exec oldnet sh -c 'cd build && ctest'                     # the protocol's, the runtime's and the model's tests, the simulator's scenarios
docker exec oldnet ./build/simulate --random 100 --hard          # 100 simulated runs with random failures
docker exec oldnet tests/check.sh NAME [BASE] [--model] [--local]   # every check of a change, into runs/check/NAME/
docker exec oldnet uv run --group lint ruff check                # Python lint
```
