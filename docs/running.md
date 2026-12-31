# Setting up and running

Everything runs inside one Docker container, on one host, with no GPU. This document has the setup, the commands for each kind of run and check, and the commands that print each number.

## Setting up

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
- **The emulator needs its guard on the host.** `emulator/guard/host_watch.py` watches what only the host sees (Docker, the root disk, stuck processes); the emulator does not come up while it is not running, and is taken down when it stops. Start it on the host, not in the container, from the repository's root: `systemd-run --user --unit oldnet-host-watch --property Restart=always python3 $PWD/emulator/guard/host_watch.py`. To end it: `systemctl --user stop oldnet-host-watch`.
- **Never signal PID 1** inside the container (`docker-init`): the container would exit.
- **Python** runs with uv (`pyproject.toml`, `uv.lock`). `emulator`, `experiments` and `formulas` are packages at the repository's root; run them from there as `uv run -m <package>[.<module>]`.
- **The model checker** is not in the Dockerfile yet. `spec/README.md` says what to install.

## A small simulation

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

## Real processes

These need the model's weights ([`experiments/run/`](../experiments/run/__init__.py)). The first is small: eight nodes on this host, not emulated, and one of shard 1's two is killed 2 seconds in. The run passes if the tokens equal the reference's, which it computes first if it is not there yet.

```bash
docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --fault kill:1@2
docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # its summary again; nothing is run
docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --shards-per-stage 16 \
  --replication 3 --shards-per-node 32 --cpus 14-23,46-55 --dilation 6 --n-gen 20 --timeout 400
# 960 emulated nodes, 6 times slower than the device; --cpus names the hardware threads the nodes share, which the
# container must have, and the container needs more memory than above (see "Setting up")
```

A run's directory, `runs/runtime/<run>`, can be given to `experiments.record` and `experiments.playback.site` in place of an events file.

## The emulator, the odds, the checks

The emulator on its own:

```bash
docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
docker exec -u root oldnet uv run -m emulator check    # the reference config; or check <config.toml>
docker exec -u root oldnet uv run -m emulator up
docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.1
docker exec -u root oldnet uv run -m emulator down
```

The odds, computed exactly, and how fast a token could be:

```bash
docker exec oldnet ./build/survival-odds --odds 1600 32 800 1200   # 1600 nodes storing 32 shards each, 800 or 1200 destroyed
docker exec oldnet ./build/survival-odds --most 1600 8 0.99       # the most that may be destroyed at 99% odds
docker exec oldnet uv run -m formulas.ideal_time                  # how fast a token could be here, by the best way found
```

Checks:

```bash
docker exec oldnet sh -c 'cd build && ctest'                      # the unit tests and the simulator's scenarios
docker exec -e TLC_CPUS=0-7,32-39 oldnet spec/run.sh --fast       # half of the specifications' configurations
docker exec oldnet uv run -m experiments.llama.model_check        # the model against llama.cpp
docker exec oldnet uv run -m experiments.llama.model_check --split   # ... with split layers, in one process
docker exec -u root oldnet uv run -m emulator.validate all        # the emulator's own checks (nothing may be up)
docker exec oldnet tests/check.sh --quick NAME                    # the check of a change, in a few minutes, into runs/check/NAME/
docker exec oldnet tests/check.sh NAME                            # the whole check, from an empty build
docker exec oldnet uv run ruff check                              # Python lint
```

## Where the numbers are

What was measured is not written in the repository's documents. It changes with the program, and each number comes out of a command:

| the question | where the answer is printed |
|---|---|
| How many nodes may be destroyed, and with what odds? | `survival-odds`, which computes it exactly |
| How long does a token take, and how long does a fault hold the request up? | `experiments.record.table`, of any recorded run, simulated or real |
| Which part of a recovery took how long? | `experiments.record.recoveries` |
| Where does a token's time go? | `experiments.record.steps` |
| Did the run pass? | `experiments.record.verdict` |
| How fast could a token be on these devices and this network, by the best way found? | `formulas.ideal_time` |
