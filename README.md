# Yith

**Yith** is a protocol for running a language model that is far larger than any one node, on many nodes that may be destroyed at any time. A request in progress completes, with every token bit for bit what the model computed in one place would give, as long as every part of the model is still held by some surviving node. There is no leader, no quorum, no lease and no special node.

It is about a single request, from its start to its end. Two questions are asked of it: how fast many small nodes can answer the request together, and how large a fraction of them can be destroyed, at any moment, with the request still answered.

This repository holds the protocol (`protocol/`), its specifications (`spec/`), and **OldNet**, its implementation: the model's computation, a runtime, a simulator and an emulator. The instance evaluated here is OldNet on one model and one kind of node, a 35-billion-parameter model on up to 1600 nodes of 200 MiB each. OldNet is a research prototype, and everything in it has run on one host.

## The problem

A model far larger than a node must be cut inside its layers and spread over many nodes. How many nodes it needs is fixed by the model and the node, and nodes beyond that number do not make a request faster. They are spares, and what spares are for is resilience: a request should complete even if most of the nodes are destroyed at once, and the model should stop only when some part of it is left on no node.

Fault tolerance as it is usually built does not turn spares into that. It depends on a controller, a majority, or a client that must stay alive, and a majority, of any size, stops before half the nodes are gone.

## The idea

Inference can be made deterministic: the same inputs in the same order give the same bits on every node. Each value a node computes is then fixed, bit for bit, by its name: which request, which step, which stage, which shard. Any surviving copy of a value serves, computing a value twice does no harm, and nothing has to be agreed on.

Yith builds on that:

- **A node moves forward only on what it holds.** It never acts on "nobody has this". It guesses that another node is gone only to repair, where a wrong guess costs time and nothing else.
- **Values are kept, so no node steps back.** Each node logs what its steps took and produced until the request ends. A node that lost its state, or that takes over a shard, replays from the logs. No other node computes anything again.
- **No node decides for another.** Every node keeps a roster of who is on which shard and what each storage holds, passed on by gossip. A shard left with no node is filled by a spare one, and each node works out for itself, from its own roster, whether it is the one to go. Nodes that work it out differently for a while cause extra moves and nothing worse.
- **Values are pulled by name.** A node asks whoever may hold what it lacks, and asks another when one does not deliver. There are no sessions, sequence numbers or acknowledgements, because a value is the same whoever sends it and a value that arrives twice is stored once.
- **Optimizations only save time.** There are four: asks that wait at the node that will produce the value, all-reduces exchanged in slices, parities, and snapshots of the KV cache. Each has a switch, and with all of them off every request still completes with the same tokens.

[`docs/`](docs/README.md) explains the design: the rules, the reasons for them, and where each is in the code.

### What it promises, and on what

- **Right.** Every token is bit for bit the reference's, whatever fails.
- **Complete.** Once faults stop, a request completes whenever as many nodes are left as there are shards and each shard's weights are still in the storage of one of them. No scheme that stores whole copies of the weights can do with less.

It takes for granted that all nodes compute the same bits (one kind of processor, one program), that nodes do not lie, that a node's storage is either intact or wholly lost, that nodes are destroyed at random and not picked, that the set of nodes is fixed, and that the requester, which is outside the nodes, is not lost for good.

It does not cover several requests computed at once (requests wait their turn), new nodes joining or lost copies being made again, nodes that lie, or a computation that is not stages of shards.

## The instance

| | |
|---|---|
| model | Qwen4-35B-A3B at 4 bits (Q4_K_M), about 20 GiB |
| node | 200 MiB of memory, one core at 0.25 GHz, 0.5 GB/s of memory bandwidth, a slow storage card (`duo256m` in `device/spec.h`) |
| network | wide-area: 20 Mbit/s up and 100 down, 20 ms one way between any two nodes, one datagram in a thousand lost |
| layout | 20 stages of 16 shards, 320 shards; each shard on 1 to 5 nodes, so 320 to 1600 nodes; each node stores the weights of 32 shards |

The model is about a hundred times a node's memory, and no node holds one layer. The node is sized after a small single-board computer, but no such board was used: every node is an emulated process.

### Where the numbers are

What was measured is not written here or in `docs/`. It changes with the program, and each number comes out of a command:

| the question | where the answer is printed |
|---|---|
| How many nodes may be destroyed, and with what odds? | `survival-odds`, which computes it exactly |
| How long does a token take, and how long does a fault hold the request up? | `experiments.record.table`, of any recorded run, simulated or real |
| Which part of a recovery took how long? | `experiments.record.recoveries` |
| Where does a token's time go? | `experiments.record.steps` |
| Did the run pass? | `experiments.record.verdict` |
| What is the least time the devices and the network leave for a token? | `formulas.ideal_time` |

[Use](#use) has the commands.

## How it is checked

Everything runs on one large host, with no GPU.

- **Specifications** ([`spec/`](spec/README.md)). TLA+ models in four layers, each small enough that the model checker tries every order in which things can happen, faults among them. A rule is in a model together with a broken variant that a named property must catch. Checked is not proved: the worlds are small, and the layers are joined by sentences that are read, not checked as one.
- **The simulator** (`simulator/`) runs the same protocol code for a whole network inside one process, with a simulated network and devices and a stand-in model whose values are hashes with the real model's sizes and times. A run is repeatable from its seed, so a failure can be run again byte for byte. On every run an oracle checks, without reading the code's own judgements, the properties that a run can show.
- **Real processes** (`runtime/`, `emulator/`). Each node is a process in its own network namespace and memory-limited cgroup, connected by shaped links, and computes the real model on real weights. Each node charges itself the time that the device's core, memory and storage would take, so the timings are the device's.
- **Exactness.** The model is held against llama.cpp (`model-check`), and every run's tokens are compared with a reference computed in one place.
- **The checks are checked.** A protocol broken on purpose (`tests/mutations/`) must be caught by the tests and by the oracle.

The protocol's code does no input or output and reads no clock, so the simulator and the real processes run the same code, each with its own network, compute side and storage. [`docs/experiments.md`](docs/experiments.md) tells what each of these can show and what it cannot.

## Limits

- **One host.** The nodes and the wide-area network are emulated. Nothing has run on separate machines or on a real network. A node paces what it sends to its link's nominal rate, and there is no congestion control.
- **One instance.** One model, one kind of node, one layout. Any other shape has been in simulation only.
- **The same bits everywhere.** Processors that compute different bits are not supported.
- **Fixed membership.** Destroyed nodes are not replaced and lost copies are not made again.
- **Long requests.** A shard that loses all its nodes pauses the request until another node has replayed the steps since the last snapshot of its KV cache: at most `snapshot_every` steps (`protocol/base/settings.h`), or twice as many where the latest had not been copied yet. A stage that loses all its nodes is computed again from the request's start.
- **Every node knows every node.** The roster and the liveness that nodes pass on grow with the number of nodes.

## Layout

| path | what |
|---|---|
| `docs/` | the design, for readers of the code |
| `protocol/` | C++: Yith, every rule of it; no I/O, no clock, no model |
| `spec/` | TLA+: the protocol's rules in models that are checked through |
| `simulator/` | C++: `simulate`, a whole network in one process |
| `runtime/` | C++: `compute-node` and `requester`, which run the protocol on the model and a real network; `model-info` |
| `model/` | C++: the model on one node, on llama.cpp's ggml |
| `planning/` | C++: `plan`, how the layers are divided and what a node's memory holds |
| `device/` | C++: the small computer a node stands for, and how a node is charged its time; `device-info` |
| `emulator/` | Python and C: the emulated nodes and network, and the emulator's own checks (`validate/`) |
| `experiments/` | Python and C++: runs of the system, the model against llama.cpp (`model-check`, `dump-ref`), the playback page |
| `formulas/` | Python and C++: the mathematical model of survival, time, memory and recovery; `survival-odds` |
| `tests/` | the unit tests of every part, the checks of the code's structure, and `check.sh`, which runs every check of a change |
| `common/` | what several parts share |
| `third_party/llama.cpp` | not tracked: llama.cpp at commit `dd3417b`, whose ggml the C++ builds on |
| `weights/` | not tracked: the model's GGUF files |
| `runs/` | not tracked: every run's output |

## Getting started

Everything runs inside a Docker container. The host needs Docker, KVM, and the `tun` and `vhost-net` devices. The container needs the `NET_ADMIN` and `SYS_ADMIN` capabilities and no AppArmor profile, since it creates network namespaces, traffic shapers and cgroups. It does not need `--privileged`.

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

- **Give the container a fixed set of CPUs** (`--cpuset-cpus`), not a time quota (`--cpus`). When a quota runs out, the whole container stops until the next period, which freezes every node at once. Eight cores with both hardware threads are enough for small runs. The set and the memory can be changed without recreating the container: `docker update --cpuset-cpus ... --memory ... oldnet`.
- **Large runs of real processes are slowed down.** Many nodes share a hardware thread, so their time is stretched by a factor (`--dilation`): every link and every process goes that many times slower, and the times reported are the device's. Before a run starts, `experiments.run` checks that the host has the memory for it.
- **The RAM disk** keeps load times steady: every node loads its shard from the model's files, and a shared disk can turn seconds into minutes. The experiments read from `/models-ram` when it is there, otherwise from `weights/`.
- **Setting up nodes needs root** inside the container (`docker exec -u root oldnet ...`). Building and everything else run as the default `ubuntu` user.
- **Never signal PID 1** inside the container (`docker-init`): the container would exit.
- **Python** runs with uv (`pyproject.toml`, `uv.lock`). `emulator`, `experiments` and `formulas` are packages at the repository's root; run them from there as `uv run -m <package>[.<module>]`.
- **The model checker** is not in the Dockerfile yet. `spec/README.md` says what to install.

## Use

### A small simulation

The simulator needs neither the model nor root. This one has 64 nodes on 16 shards, and half of them are destroyed 8 seconds in:

```bash
docker exec oldnet ./build/simulate --stages 4 --shards-per-stage 4 --replication 4 --shards-per-node 4 \
  --n-gen 12 --fault killrand:0.5@8 --seed 1 --events runs/small.events
```

It takes about a second and prints one line, `simulation-result:`, with `ok=1` if the run passed. The events that it wrote say the rest:

```bash
docker exec oldnet uv run -m experiments.record.verdict runs/small.events      # whether it passed, rule by rule
docker exec oldnet uv run -m experiments.record.table runs/small.events        # the run in one row: a token's time, the pause
docker exec oldnet uv run -m experiments.record.recoveries runs/small.events   # each recovery in its three parts
docker exec oldnet uv run -m experiments.record.steps runs/small.events        # where the time of the steps went
```

To watch the run, make the page that plays it back and open it from any file server:

```bash
docker exec oldnet uv run -m experiments.playback.site runs/page runs/small.events
```

More simulations:

```bash
docker exec oldnet ./build/simulate --suite                 # the scenarios, each with the outcome it must have
docker exec oldnet ./build/simulate --random 100 --hard     # 100 runs with random faults, on a bad network
docker exec oldnet ./build/simulate --stages 20 --shards-per-stage 16 --replication 3 --extra-nodes 0 \
  --shards-per-node 32 --profile simulator/profiles/qwen4-20x16.txt --n-gen 16 --prompt 7 --loss 0.001 \
  --fault killrand:0.5@30 --seed 2                          # the instance at 960 nodes, half destroyed at 30 s
```

### Real processes

These need the model's weights ([`experiments/run/`](experiments/run/__init__.py)). The first is small: eight nodes on this host, not emulated, and one of shard 1's two is killed 2 seconds in. The run passes if the tokens equal the reference's, which it computes first if it is not there yet.

```bash
docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --fault kill:1@2
docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # its summary again; nothing is run
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --shards-per-stage 16 \
  --replication 3 --shards-per-node 32 --cpus 14-23,46-55 --dilation 6 --n-gen 20 --timeout 400
# 960 emulated nodes, 6 times slower than the device; --cpus names the hardware threads the nodes share, which the
# container must have, and the container needs more memory than above (see "Getting started")
```

A run's directory, `runs/runtime/<run>`, can be given to `experiments.record` and `experiments.playback.site` in place of an events file.

### The emulator, the odds, the checks

The emulator on its own:

```bash
docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root oldnet uv run -m emulator check    # the reference config; or check <config.toml>
docker exec -u root oldnet uv run -m emulator up
docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.1
docker exec -u root oldnet uv run -m emulator down
```

The odds, computed exactly, and the least time a token can take:

```bash
docker exec oldnet ./build/survival-odds --odds 1600 32 800 1200   # 1600 nodes storing 32 shards each, 800 or 1200 destroyed
docker exec oldnet ./build/survival-odds --most 1600 8 0.99       # the most that may be destroyed at 99% odds
docker exec oldnet uv run -m formulas.ideal_time                  # the least time that the devices and the network leave
```

Checks:

```bash
docker exec oldnet sh -c 'cd build && ctest'                      # the unit tests and the simulator's scenarios
docker exec oldnet spec/run.sh --fast                             # half of the specifications' configurations
docker exec oldnet uv run -m experiments.llama.model_check        # the model against llama.cpp
docker exec oldnet uv run -m experiments.llama.model_check --split   # ... with split layers, in one process
docker exec -u root oldnet uv run -m emulator.validate all        # the emulator's own checks (nothing may be up)
docker exec oldnet tests/check.sh --quick NAME                    # the check of a change, in a few minutes, into runs/check/NAME/
docker exec oldnet tests/check.sh NAME                            # the whole check, from an empty build
docker exec oldnet uv run ruff check                              # Python lint
```

## License

Apache License 2.0: see [LICENSE](LICENSE). The code under `third_party/` keeps the licenses it came with.
