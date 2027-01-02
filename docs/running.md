# Setting up and running

What can be run depends on what is at hand. The protocol is checked in three ways that need no model and no large machine: the simulator, the specifications and the formulas. The real model on real processes needs the model's weights. Emulated devices by the hundred need a large host, and are described here as they are run, not as something any machine will do.

| to run | it needs |
|---|---|
| the protocol's unit tests, the simulator, the specifications, the formulas, the playback page | Linux, a C++23 compiler (built and checked with GCC 15), CMake; no model, no root, a laptop's memory |
| the real model on a few real processes | besides: the model's weights and llama.cpp, and memory for the weights |
| real processes as emulated devices, up to the whole layout | besides: a container with the capabilities below, root inside it, and a host with the threads and the memory for the nodes |

## The protocol and the simulator

The Dockerfile has the compiler and the tools. The container needs no capabilities for this:

```bash
docker build -t oldnet:26.04 - < Dockerfile
docker run -d --name oldnet --init -p 127.0.0.1:8000:8000 -v $PWD:$PWD -w $PWD oldnet:26.04 sleep infinity
docker exec oldnet sh -c 'cmake -S . -B build && cmake --build build -j'
docker exec oldnet uv sync
```

The published port is the playback's, below. The build fetches nothing: it builds the protocol, the planning and the simulator with their tests, and says so. Without Docker the same two `cmake` commands do, with GCC 15 and CMake 3.20 or later (Clang 21 builds it too, with a few warnings of its own, and a simulation comes out the same, byte for byte); the Python is run with [uv](https://docs.astral.sh/uv/) (`pyproject.toml`, `uv.lock`), and the specifications need Java 21 and TLC (`TLA_JAR=/path/to/tla2tools.jar`, [`spec/README.md`](../spec/README.md)). The commands below are written for the container; outside it, leave `docker exec oldnet` out.

```bash
docker exec oldnet sh -c 'cd build && ctest'               # the unit tests and the simulator's scenarios
docker exec oldnet spec/run.py --fast                      # half of the specifications' configurations, in a minute or two
docker exec oldnet ./build/survival-odds --odds 1600 8 800 1200 1280   # 1600 nodes storing 8 shards each: the odds with 800, 1200 or 1280 destroyed
docker exec oldnet ./build/survival-odds --most 1600 8 0.99        # the most that may be destroyed at 99% odds
docker exec oldnet uv run -m formulas.survival             # the odds of failure as exact fractions, and what other designs would keep
docker exec oldnet uv run -m formulas.ideal_time           # how fast a token could be, by the best way found
```

### A small simulation

This one has 64 nodes on 16 shards, and half of them are destroyed 8 seconds in:

```bash
docker exec oldnet ./build/simulate --stages 4 --shards-per-stage 4 --replication 4 --shards-per-node 4 \
  --n-gen 12 --fault killrand:0.5@8 --seed 1 --events runs/small.events
```

It takes about a second and prints one line, `simulation-result:`, with `ok=1` if the run passed. `runs/` is where every run's output goes, and nothing in it is tracked.

To watch the run, start the playback, which serves the page with the runs that `runs/` holds, and open http://localhost:8000/:

```bash
docker exec -it oldnet uv run -m experiments.playback.serve
```

It stays up. A run made meanwhile is among the page's choices when the page is loaded again, so the simulator can be run again with other arguments and another name for its events file ([`verification/playback.md`](verification/playback.md)).

The events that a run wrote say the rest:

```bash
docker exec oldnet uv run -m experiments.record.verdict runs/small.events      # whether it passed, rule by rule
docker exec oldnet uv run -m experiments.record.table runs/small.events        # the run in one row: a token's time, the pause
docker exec oldnet uv run -m experiments.record.recoveries runs/small.events   # each recovery in its three parts
docker exec oldnet uv run -m experiments.record.steps runs/small.events        # where the time of the steps went
```

Where no service can run, the same page is made as a directory for any file server, or with one run as a single file that opens from a disk:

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

The simulator runs in one thread. A run of the whole layout, 1600 nodes, takes a core for an hour or so and a few gigabytes of memory.

## The real model on real processes

These need the model's weights and llama.cpp, whose ggml the model is computed with ([`experiments/run/`](../experiments/run/__init__.py)). The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), under the Apache 2.0 license; the files are its `Q4_K_M` quantization from [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), three GGUF files.

```bash
# the build, with the model's side chosen: it fetches llama.cpp at the commit the model was checked against into
# third_party/ and builds it, once, and then the model, the real processes and the emulator's programs too
docker exec oldnet sh -c 'cmake -S . -B build -DREAL_PROCESSES=ON && cmake --build build -j'

# the model: the three files Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf in weights/ (their checksums are below)
docker exec oldnet uv run -m experiments.llama.model_check        # the model against llama.cpp, bit for bit
```

| file | bytes | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` | 10,948,032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` | 27,989,660,224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` | 4,897,230,240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

The first run is small: eight nodes on this host, not emulated, and one of shard 1's two is killed 2 seconds in. The run passes if the tokens equal the reference's, which it computes first if it is not there yet.

```bash
docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --fault kill:1@2
docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # its summary again; nothing is run
```

A run's directory, `runs/runtime/<run>`, can be given to `experiments.record` and `experiments.playback.site` in place of an events file, and the playback offers the runs under `runs/runtime/` with the others.

Every node loads its shard from the model's files, and a shared disk can turn seconds into minutes. A RAM disk keeps load times steady; the experiments read from `/models-ram` when it is there, otherwise from `weights/`. It is mounted after every start of the container, and needs root in it:

```bash
docker exec -u root oldnet sh -c 'mkdir -p /models-ram && mount -t tmpfs -o size=33g tmpfs /models-ram && chown ubuntu /models-ram'
docker exec oldnet sh -c 'cp -L weights/Qwen4-35B-A3B-Q4_K_M-0000?-of-00003.gguf /models-ram/'
```

## Emulated devices

The emulator makes each node a small device: a network namespace with a shaped link, a cgroup with the device's memory, a clock that runs at the device's pace ([`verification/emulator.md`](verification/emulator.md)). It is what the layout of hundreds of nodes is run on. It asks more of the host than anything above, and it has been run on one host: this section says what it needs, not that any machine will do.

**The container** needs the `NET_ADMIN` and `SYS_ADMIN` capabilities and no AppArmor profile, since the emulator creates network namespaces, traffic shapers and cgroups in it. It does not need `--privileged`. Make it with these in place of the plain `docker run` above:

```bash
docker run -d --name oldnet --init --cpuset-cpus <the CPUs> --memory <the memory> --memory-swap <the same> \
  --pids-limit 100000 --cap-add NET_ADMIN --cap-add SYS_ADMIN --security-opt apparmor=unconfined \
  -p 127.0.0.1:8000:8000 -v $PWD:$PWD -w $PWD oldnet:26.04 sleep infinity
docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
```

- **Give the container a fixed set of CPUs** (`--cpuset-cpus`), not a time quota (`--cpus`). When a quota runs out, the whole container stops until the next period, which freezes every node at once. The set and the memory can be changed without recreating the container: `docker update --cpuset-cpus ... --memory ... oldnet`.
- **Setting up nodes needs root** inside the container (`docker exec -u root oldnet ...`). Building and everything else run as the default `ubuntu` user.
- **The emulator needs its guard on the host.** `emulator/guard/host_watch.py` watches what only the host sees (Docker, the root disk, stuck processes); the emulator does not come up while it is not running, and is taken down when it stops. Start it on the host, not in the container, from the repository's root: `systemd-run --user --unit oldnet-host-watch --property Restart=always python3 $PWD/emulator/guard/host_watch.py`. To end it: `systemctl --user stop oldnet-host-watch`.
- **Never signal PID 1** inside the container (`docker-init`): the container would exit.

**The host.** A node is held to its device's memory, so a run of N nodes can hold N times that, and the host needs it beside what the container holds already. Before a run starts, `experiments.run` weighs what its nodes may hold against what the host has available, and refuses a run that would leave the host's other users too little; `--node-holds` says what a node holds where runs of the layout were measured. Many nodes share a hardware thread, so their time is stretched by a factor (`--dilation`): every link and every process goes that many times slower, and the times reported are the device's. A host with fewer or slower threads runs the same layout with a larger factor, and takes longer. The run's report says whether the device's time was held.

What cannot be read from a host is written down for the one host the emulator was run on, in [`emulator/host/this_host.py`](../emulator/host/this_host.py): how its cores share caches, which CPUs the emulator's own checks take, how much of the host's memory is left to its other users. Another host needs its own numbers there, and nowhere else.

```bash
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --shards-per-stage 16 \
  --replication 3 --shards-per-node 32 --cpus <the nodes' CPUs> --dilation 6 --n-gen 20 --timeout 400
# 960 emulated nodes, 6 times slower than the device; --cpus names the hardware threads the nodes share, which the
# container must have
```

The emulator on its own:

```bash
docker exec -u root oldnet uv run -m emulator check    # the reference config; or check <config.toml>
docker exec -u root oldnet uv run -m emulator up
docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.1
docker exec -u root oldnet uv run -m emulator down
docker exec -u root oldnet uv run -m emulator.validate all        # the emulator's own checks (nothing may be up)
```

## The checks of a change

```bash
docker exec oldnet tests/check.py --quick NAME                    # the check of a change, in a few minutes, into runs/check/NAME/
docker exec oldnet tests/check.py NAME                            # the whole check, from an empty build
docker exec oldnet uv run ruff check                              # Python lint
docker exec oldnet spec/run.py --all                              # every configuration of the specifications: hours
```

`tests/check.py` builds everything, the model's side too, and so needs the build of the section on the real model; the unit tests of the real processes read the host's performance counters, which a plain container does not give, so they need the container of the section before.

## Where the numbers are

What was measured is not written in the design documents, and the article's numbers are those of the day it was written. A number changes with the program, and each comes out of a command:

| the question | where the answer is printed |
|---|---|
| How many nodes may be destroyed, and with what odds? | `survival-odds`, which computes it exactly |
| How long does a token take, and how long does a fault hold the request up? | `experiments.record.table`, of any recorded run, simulated or real |
| Which part of a recovery took how long? | `experiments.record.recoveries` |
| Where does a token's time go? | `experiments.record.steps` |
| Did the run pass? | `experiments.record.verdict` |
| How fast could a token be on these devices and this network, by the best way found? | `formulas.ideal_time` |
